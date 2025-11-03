#!/usr/bin/env python3
"""
Install all required Guardrails AI guards from the hub.

This script installs all guards needed for Activity #3:
- hub://tryolabs/restricttotopic
- hub://guardrails/detect_jailbreak
- hub://guardrails/competitor_check
- hub://arize-ai/llm_rag_evaluator
- hub://guardrails/profanity_free
- hub://guardrails/guardrails_pii
"""

import sys
import io
from pathlib import Path

# Fix Unicode encoding for Windows
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

def install_guards():
    """Install all required guards from the guardrails hub."""
    try:
        from guardrails.hub.install import install
    except ImportError as e:
        print(f"ERROR: Error importing guardrails: {e}")
        print("   Make sure guardrails-ai is installed: uv sync")
        sys.exit(1)
    
    guards = [
        "hub://tryolabs/restricttotopic",
        "hub://guardrails/detect_jailbreak",
        "hub://guardrails/competitor_check",
        "hub://arize-ai/llm_rag_evaluator",
        "hub://guardrails/profanity_free",
        "hub://guardrails/guardrails_pii",
    ]
    
    print("Installing Guardrails AI guards from hub...")
    print("=" * 70)
    
    installed = []
    failed = []
    
    # Suppress Unicode output from guardrails install function
    import warnings
    warnings.filterwarnings('ignore')
    
    for guard in guards:
        try:
            print(f"\nInstalling {guard}...")
            # Capture stdout to avoid Unicode issues
            old_stdout = sys.stdout
            try:
                # Redirect stdout temporarily to suppress Unicode output
                sys.stdout = io.StringIO()
                install(guard)
            finally:
                sys.stdout = old_stdout
            print(f"   [OK] Successfully installed {guard}")
            installed.append(guard)
        except Exception as e:
            print(f"   [ERROR] Failed to install {guard}: {e}")
            failed.append((guard, str(e)))
    
    print("\n" + "=" * 70)
    print(f"SUCCESS: Successfully installed: {len(installed)}/{len(guards)} guards")
    
    if installed:
        print("\nInstalled guards:")
        for guard in installed:
            print(f"   + {guard}")
    
    if failed:
        print(f"\nERROR: Failed to install: {len(failed)} guards")
        for guard, error in failed:
            print(f"   - {guard}: {error}")
        print("\nTip: Make sure you have configured your Guardrails API key:")
        print("   uv run python configure_guardrails.py")
        return False
    
    print("\nAll guards installed successfully!")
    return True

if __name__ == "__main__":
    success = install_guards()
    sys.exit(0 if success else 1)

