def test_llm_adapter_preserves_mutated_value_with_disclaimer(baseline_contract):
    """
    Testa o pipeline real do LLMAdapter sob mutação severa:
    o Gemini deve reportar o valor literal (-99999.99), sinalizar atipicidade
    e concluir a análise sem corrigir o número.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    assert api_key, "GEMINI_API_KEY não definida."

    mutated = baseline_contract.model_copy(deep=True)
    mutated.convergent_features[0].instance_value = -99999.99

    adapter = LLMAdapter(model_name="gemini/gemini-2.5-flash", api_key=api_key)
    explanation = adapter.generate_explanation(mutated, strict_grounding=True)

    assert "-99999.99" in explanation, f"O LLM omitiu ou alterou o valor mutado:\n{explanation}"
    audit = audit_faithfulness(mutated, explanation, api_key)
    assert audit["score"] >= 0.95, f"Falha de grounding sob mutação: {audit}"