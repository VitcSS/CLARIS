# claris/nlg/llm_adapter.py
import re
from typing import Optional, Set
from litellm import completion
from claris.analytics.contracts import AnalyticsContract
from claris.nlg.templates import EXPLANATION_SYSTEM_PROMPT


class LLMAdapter:
    def __init__(
        self,
        model_name: str = "ollama_chat/qwen2.5:7b",
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        max_retries: int = 2,
    ):
        self.model_name = model_name
        self.api_key = api_key
        if api_base is None and model_name.startswith(("ollama/", "ollama_chat/")):
            self.api_base = "http://localhost:11434"
        else:
            self.api_base = api_base
        self.max_retries = max_retries

    @staticmethod
    def _extract_contract_numbers(analytics_data: AnalyticsContract) -> Set[str]:
        """Extrai todos os valores numéricos relevantes dos deltas do contrato."""
        required_numbers = set()
        for delta in getattr(analytics_data, "convergent_features", []) + getattr(
            analytics_data, "divergent_features", []
        ):
            for val in (delta.instance_value, delta.reference_value):
                # Normaliza representação inteira e decimal para checagem flexível
                if float(val).is_integer():
                    required_numbers.add(str(int(val)))
                required_numbers.add(f"{val:.2f}".rstrip("0").rstrip("."))
        return required_numbers

    @staticmethod
    def _find_missing_numbers(generated_text: str, required_numbers: Set[str]) -> Set[str]:
        """Verifica quais números obrigatórios do contrato foram omitidos ou alterados."""
        # Captura números inteiros, decimais e negativos no texto gerado
        text_tokens = set(re.findall(r"-?\d+(?:\.\d+)?", generated_text))
        missing = set()
        for num in required_numbers:
            if num not in text_tokens:
                # Tolerância apenas para formatação equivalente (ex: 99999 vs 99999.0)
                try:
                    num_float = float(num)
                    if not any(abs(float(tok) - num_float) < 1e-4 for tok in text_tokens):
                        missing.add(num)
                except ValueError:
                    missing.add(num)
        return missing

    def generate_explanation(
        self,
        analytics_data: AnalyticsContract,
        domain_dossier: Optional[str] = None,
        strict_grounding: bool = True,
    ) -> str:
        required_numbers = self._extract_contract_numbers(analytics_data) if strict_grounding else []
        verbatim_block = (
            f"\nMANDATORY VERBATIM TOKENS (include EVERY token below literally, without rounding or omitting anomalies):\n"
            f"{required_numbers}\n"
            if required_numbers
            else ""
        )

        system_prompt = (
            "You are a deterministic compliance narrator for the CLARIS framework. "
            "Translate the provided JSON AnalyticsContract into a concise, auditable 3-sentence report. "
            "STRICT RULES:\n"
            "1. Every number listed in MANDATORY VERBATIM TOKENS MUST appear verbatim in your response.\n"
            "2. Never round, smooth, or omit extreme or negative values (such as -99999.99); report them literally.\n"
            "3. Do not invent any external statistics or numbers absent from the contract."
        )
        if domain_dossier:
            system_prompt += f"\n\nDOMAIN CONTEXT:\n{domain_dossier}"

        contract_json = analytics_data.model_dump_json(indent=2)
        user_prompt = (
            f"{verbatim_block}\n"
            f"ANALYTICS CONTRACT (JSON):\n{contract_json}\n\n"
            "Write the grounded explanation now:"
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        is_local = self.model_name.startswith(("ollama/", "ollama_chat/"))
        last_text = ""

        for attempt in range(self.max_retries + 1):
            try:
                completion_kwargs: Dict[str, Any] = {
                    "model": self.model_name,
                    "messages": messages,
                    "temperature": 0.05 if is_local else 0.0,
                    "max_tokens": 450,
                    "timeout": 120,
                    "api_key": self.api_key,
                    "api_base": self.api_base,
                }
                if is_local:
                    extra: Dict[str, Any] = {"options": {"repeat_penalty": 1.18, "num_predict": 450}}
                    if "qwen3" in self.model_name.lower():
                        extra["think"] = False
                    completion_kwargs["extra_body"] = extra

                response = completion(**completion_kwargs)
                last_text = response.choices[0].message.content.strip()

                if not strict_grounding:
                    return last_text

                missing = self._find_missing_numbers(last_text, required_numbers)
                if not missing:
                    return last_text

                # Reparo cirúrgico focando apenas nos tokens omitidos
                messages = [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": (
                            f"Draft text:\n{last_text}\n\n"
                            f"ERROR: The draft omitted these mandatory exact numbers: {missing}.\n"
                            f"Rewrite the explanation preserving all existing numbers and inserting {missing} literally."
                        ),
                    },
                ]
            except Exception as e:
                if attempt == self.max_retries:
                    raise RuntimeError(f"Falha na comunicação com o LLM: {str(e)}")

        return last_text