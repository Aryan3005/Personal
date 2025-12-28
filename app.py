from flask import Flask, render_template, request, jsonify
import os
from llm_rag import RAGSystem

app = Flask(__name__, template_folder='templates')

rag_system = RAGSystem(docs_dir="test_docs")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/portfolio')
def portfolio():
    return render_template('portfolio.html')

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

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8080))
    app.run(host='0.0.0.0', port=port, debug=False)
