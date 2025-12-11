#!/usr/bin/env python3
"""Check which .env file is being read and what values are loaded"""
import os
from pathlib import Path

print("="*70)
print("CHECKING ENVIRONMENT VARIABLE SOURCES")
print("="*70)

# Check shell environment BEFORE loading .env
print("\n1. Shell Environment (before loading .env):")
shell_api_key = os.environ.get('ALPACA_API_KEY')
shell_secret = os.environ.get('ALPACA_SECRET_KEY')
print(f"   ALPACA_API_KEY: {shell_api_key[:20] + '...' if shell_api_key else 'NOT SET'}")
print(f"   ALPACA_SECRET_KEY: {shell_secret[:20] + '...' if shell_secret else 'NOT SET'}")

# Check .env file contents directly
print("\n2. Reading .env file directly:")
env_path = Path('.env')
if env_path.exists():
    print(f"   Location: {env_path.absolute()}")
    with open(env_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                if '=' in line:
                    key, value = line.split('=', 1)
                    if 'API_KEY' in key or 'SECRET' in key:
                        # Show first 20 chars only
                        display_value = value[:20] + '...' if len(value) > 20 else value
                        print(f"   {key} = {display_value}")
                    else:
                        print(f"   {key} = {value}")
else:
    print("   .env file NOT FOUND!")

# Now load with dotenv
print("\n3. After loading with python-dotenv:")
from dotenv import load_dotenv
load_dotenv(override=True)  # Force override shell vars

loaded_api_key = os.getenv('ALPACA_API_KEY')
loaded_secret = os.getenv('ALPACA_SECRET_KEY')
print(f"   ALPACA_API_KEY: {loaded_api_key[:20] + '...' if loaded_api_key else 'NOT SET'}")
print(f"   ALPACA_SECRET_KEY: {loaded_secret[:20] + '...' if loaded_secret else 'NOT SET'}")

print("\n4. Comparison:")
if shell_api_key and shell_api_key != loaded_api_key:
    print("   ⚠️  WARNING: Shell environment has DIFFERENT keys than .env file!")
    print("   The shell environment takes precedence unless override=True")
elif shell_api_key:
    print("   ℹ️  Keys are set in BOTH shell and .env (values match)")
else:
    print("   ✓ Keys are only in .env file (no shell override)")

print("\n" + "="*70)
print("The script is using these keys:")
print("="*70)
print(f"API Key: {loaded_api_key[:20]}..." if loaded_api_key else "API Key: NOT SET")
print(f"Secret:  {loaded_secret[:20]}..." if loaded_secret else "Secret: NOT SET")
