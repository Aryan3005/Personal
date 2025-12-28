from flask import Flask, render_template, request, jsonify
import os
from llm_rag import RAGSystem

# Tell Flask to look for templates in the current directory
app = Flask(__name__, template_folder='.')

# Initialize your RAG system
rag_system = RAGSystem(docs_dir="test_docs")

# Homepage
@app.route('/')
def index():
    return render_template('index.html')

# Portfolio page
@app.route('/portfolio')
def portfolio():
    return render_template('portfolio.html')

# RAG API endpoint
@app.route('/api/rag', methods=['POST'])
def rag():
    data = request.json or {}
    query = data.get("query", "").strip()

    if not query:
        return jsonify({
            'response': "Ask me about my skills, projects, or experience.",
            'sources': []
        })

    result = rag_system.generate(query)
    return jsonify({
        'response': result.get("response", ""),
        'sources': result.get("sources", [])
    })

# Run the app
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8080))
    print("Running Flask app...")
    print("Template folder:", app.template_folder)
    print("Current working dir:", os.getcwd())
    app.run(host='0.0.0.0', port=port, debug=True)
