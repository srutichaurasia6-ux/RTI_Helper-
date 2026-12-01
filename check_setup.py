"""Run this first to verify your API key and model access: python check_setup.py"""
import rag

chunks = rag.load_chunks()
print(f"1. Documents: {len(chunks)} chunks from {sorted({c['file'] for c in chunks})}")

client = rag.get_client()
if not client:
    raise SystemExit("2. No API key found. Create the .env file (offline mode still works!).")
print("2. API key found")

print("3. Flash models listed for your key:")
for model in client.models.list():
    if "flash" in model.name:
        print("   ", model.name.removeprefix("models/"))

for name in rag.LLM_MODELS:
    try:
        reply = client.interactions.create(model=name, input="Reply with: OK", store=False, timeout=15.0)
        print(f"4. {name}: works ({reply.output_text.strip()})")
    except Exception as error:
        print(f"4. {name}: FAILED - {error}")

try:
    rag.embed(client, ["test"], "RETRIEVAL_QUERY")
    print(f"5. {rag.EMBED_MODEL}: works")
except Exception as error:
    print(f"5. {rag.EMBED_MODEL}: FAILED - {error}")
