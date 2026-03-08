from core.retrieval import RetrievalEngine

engine = RetrievalEngine()

print("\nFirst query")
print(engine.query("space shuttle launch"))

print("\nSecond query (similar)")
print(engine.query("nasa shuttle launch"))

print("\nThird query (same again)")
print(engine.query("space shuttle launch"))