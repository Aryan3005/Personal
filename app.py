from flask import Flask, render_template, request, jsonify
import os
from llm_rag import RAGSystem

# index.html is in the project root
app = Flask(__name__, template_folder='.')

rag_system = None

def get_rag_system():
    global rag_system
    if rag_system is None:
        rag_system = RAGSystem(docs_dir="test_docs")
    return rag_system

@app.route("/")
def index():
    # serves root index.html
    return render_template("index.html")

@app.route("/portfolio")
def portfolio():
    # uses templates/portfolio.html
    return render_template("templates/portfolio.html")

@app.route("/api/rag", methods=["POST"])
def rag():
    try:
        data = request.get_json(silent=True) or {}
        query = (data.get("query") or "").strip()

        if not query:
            return jsonify({
                "response": "Ask me about my skills, projects, or experience.",
                "sources": []
            }), 200

        rag = get_rag_system()
        result = rag.generate(query)

        return jsonify({
            "response": result.get("response", ""),
            "sources": result.get("sources", [])
        }), 200

    except Exception as e:
        # temporary: surface backend error to help debugging
        return jsonify({
            "response": f"Backend error: {type(e).__name__}: {str(e)}",
            "sources": []
        }), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port, debug=True)
