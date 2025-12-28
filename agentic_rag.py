from llm_rag import RAGSystem
from langchain_ollama import OllamaLLM

class AgenticRAGSystem:
    def __init__(self):
        self.rag = RAGSystem()
        self.generator = OllamaLLM(model="tinyllama", temperature=0.1)
        self.evaluator = OllamaLLM(model="tinyllama", temperature=0.0)
        self.refiner = OllamaLLM(model="tinyllama", temperature=0.2)
        self.max_iterations = 2
    
    def evaluate_response(self, query: str, response: str, context: str) -> dict:
        """Evaluator Agent (LLM Call #2) - 4 dimensions check"""
        eval_prompt = f"""Evaluate this response on 4 dimensions (PASS/FAIL):

1. PERSONA: Sounds natural, not robotic?
2. CONTENT: Answers the question directly? 
3. RELEVANT: Uses provided context?
4. QUALITY: Specific examples, not vague?

QUERY: {query}
RESPONSE: {response}
CONTEXT: {context[:1000]}

Respond: VERDICT: PASS/FAIL | FEEDBACK: [specific fixes]"""
        
        critique = self.evaluator.invoke(eval_prompt)
        return "PASS" in critique.upper()
    
    def refine_response(self, query: str, response: str, context: str, feedback: str) -> str:
        """Refiner Agent (LLM Call #3) - fixes issues"""
        refine_prompt = f"""FIX these issues: {feedback}

Keep what's good. Improve:

QUERY: {query}
BROKEN: {response}
CONTEXT: {context}

REFINED RESPONSE:"""
        return self.refiner.invoke(refine_prompt).strip()
    
    def generate(self, query: str):
        """FULL AGENTIC LOOP: Generate → Evaluate → Refine (max 2x)"""
        # Step 1: Retrieve (your HybridRetriever!)
        docs = self.rag.hybrid.retrieve(query, top_k=3)
        context = "\n\n".join([f"{d.metadata['source']}: {d.page_content}" for d in docs])
        
        iteration = 0
        response = None
        
        while iteration < self.max_iterations:
            print(f"🔄 Iteration {iteration + 1}")
            
            # Generate/Refine
            if iteration == 0:
                # Initial generation
                prompt = f"CONTEXT: {context}\n\nQ: {query}\nAnswer in 3-5 sentences:"
                response = self.generator.invoke(prompt).strip()
            else:
                # Refine based on feedback
                feedback = "Make more specific. Use examples from context. Sound natural."
                response = self.refine_response(query, response, context, feedback)
            
            # Evaluate
            is_good = self.evaluate_response(query, response, context)
            print(f"   Eval: {'✅ PASS' if is_good else '❌ FAIL - refining...'}")
            
            if is_good:
                print("🎉 Released after", iteration + 1, "iterations")
                break
            
            iteration += 1
        
        return {
            "query": query,
            "final_response": response,
            "iterations": iteration + 1,
            "sources": [d.metadata['source'] for d in docs]
        }

# Test it!
if __name__ == "__main__":
    agent = AgenticRAGSystem()
    
    result = agent.generate("Tell me about my technical projects and GCP experience")
    print(f"\n🏆 FINAL:")
    print(result['final_response'])
    print(f"Sources: {', '.join(result['sources'])}")
    print(f"Iterations: {result['iterations']}")
