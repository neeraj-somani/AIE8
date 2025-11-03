#!/usr/bin/env python3
"""
Verify that all Guardrails AI guards are properly installed and can be imported.
"""

import sys
import io

# Fix Unicode encoding for Windows
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

def verify_installation():
    """Verify all guards are installed and can be imported."""
    print("Verifying Guardrails AI installation...")
    print("=" * 70)
    
    # Check guardrails base package
    try:
        import guardrails
        version = guardrails.__version__ if hasattr(guardrails, '__version__') else 'unknown'
        print(f"[OK] guardrails-ai version: {version}")
    except ImportError as e:
        print(f"[ERROR] Failed to import guardrails: {e}")
        return False
    
    # Check each guard
    guards_to_check = [
        ("RestrictToTopic", "tryolabs_grhub_restricttotopic"),
        ("DetectJailbreak", "guardrails_grhub_detect_jailbreak"),
        ("CompetitorCheck", "guardrails_grhub_competitor_check"),
        ("LlmRagEvaluator", "arize_ai_grhub_llm_rag_evaluator"),
        ("HallucinationPrompt", "arize_ai_grhub_llm_rag_evaluator"),
        ("ProfanityFree", "guardrails_grhub_profanity_free"),
        ("GuardrailsPII", "guardrails_grhub_guardrails_pii"),
    ]
    
    print("\nChecking individual guards:")
    print("-" * 70)
    
    all_imported = True
    for guard_name, module_name in guards_to_check:
        try:
            if guard_name in ["LlmRagEvaluator", "HallucinationPrompt"]:
                from guardrails.hub import LlmRagEvaluator, HallucinationPrompt
                if guard_name == "LlmRagEvaluator":
                    print(f"[OK] {guard_name} (from {module_name})")
                elif guard_name == "HallucinationPrompt":
                    print(f"[OK] {guard_name} (from {module_name})")
            else:
                exec(f"from guardrails.hub import {guard_name}")
                print(f"[OK] {guard_name} (from {module_name})")
        except ImportError as e:
            print(f"[ERROR] {guard_name} (from {module_name}): {e}")
            all_imported = False
        except Exception as e:
            print(f"[ERROR] {guard_name} (from {module_name}): {e}")
            all_imported = False
    
    # Test creating guards
    print("\n" + "=" * 70)
    print("Testing guard creation:")
    print("-" * 70)
    
    try:
        from guardrails import Guard
        from guardrails.hub import RestrictToTopic, DetectJailbreak, ProfanityFree, GuardrailsPII
        
        # Test topic guard
        topic_guard = Guard().use(RestrictToTopic(
            valid_topics=["test"],
            invalid_topics=[],
            disable_classifier=True,
            disable_llm=False,
            on_fail="exception"
        ))
        print("[OK] RestrictToTopic guard created successfully")
        
        # Test jailbreak guard
        jailbreak_guard = Guard().use(DetectJailbreak())
        print("[OK] DetectJailbreak guard created successfully")
        
        # Test profanity guard
        profanity_guard = Guard().use(ProfanityFree(
            threshold=0.8,
            validation_method="sentence",
            on_fail="exception"
        ))
        print("[OK] ProfanityFree guard created successfully")
        
        # Test PII guard
        pii_guard = Guard().use(GuardrailsPII(
            entities=["CREDIT_CARD", "SSN", "PHONE_NUMBER"],
            on_fail="fix"
        ))
        print("[OK] GuardrailsPII guard created successfully")
        
    except Exception as e:
        print(f"[ERROR] Error creating guards: {e}")
        all_imported = False
    
    print("\n" + "=" * 70)
    if all_imported:
        print("SUCCESS: All guards are properly installed and can be imported!")
        return True
    else:
        print("WARNING: Some guards could not be imported. Check the errors above.")
        return False

if __name__ == "__main__":
    success = verify_installation()
    sys.exit(0 if success else 1)

