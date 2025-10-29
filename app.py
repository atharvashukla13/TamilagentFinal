import os
import json
import datetime
import sys
from typing import Dict, List, Any

from flask import Flask, jsonify, request, redirect
from flasgger import Swagger

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

# Fix encoding issues for Tamil text on Windows
if sys.platform == "win32":
    import codecs
    sys.stdout = codecs.getwriter("utf-8")(sys.stdout.detach())
    sys.stderr = codecs.getwriter("utf-8")(sys.stderr.detach())


app = Flask(__name__)

# Configure Flask to handle UTF-8 encoding properly
app.config['JSON_AS_ASCII'] = False
app.config['JSONIFY_PRETTYPRINT_REGULAR'] = True

# Swagger configuration
app.config['SWAGGER'] = {
    'title': 'Tamil Agriformer API',
    'uiversion': 3,
    'specs_route': '/apidocs/',
    'static_url_path': '/flasgger_static',
    'swagger_ui': True,
    'specs': [
        {
            'endpoint': 'apispec',
            'route': '/apispec.json',
            'rule_filter': lambda rule: True,
            'model_filter': lambda tag: True,
        }
    ],
}
swagger = Swagger(app)


MODEL_NAME = "l3cube-pune/indic-sentence-similarity-sbert"
KNOWLEDGE_BASE_FILE = os.environ.get("KNOWLEDGE_BASE_FILE", "TamilKnowledgeBase.json")


class AgriformerService:
    def __init__(self, knowledge_base_path: str) -> None:
        self.knowledge_base_path = knowledge_base_path
        self.model: SentenceTransformer | None = None
        self.candidates: List[str] = []
        self.candidate_texts: List[str] = []
        self.candidate_embeddings: np.ndarray | None = None

    def load(self) -> None:
        if not os.path.exists(self.knowledge_base_path):
            raise FileNotFoundError(
                f"Knowledge base not found at '{self.knowledge_base_path}'. "
                "Place TamilKnowledgeBase.json next to app.py or set KNOWLEDGE_BASE_FILE."
            )

        with open(self.knowledge_base_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.candidates = []
        self.candidate_texts = []

        for feature in data.get('features', []):
            page_name = feature.get('page_name', '')
            for keyword in feature.get('keywords', []):
                self.candidates.append(page_name)
                self.candidate_texts.append(keyword)

        if len(self.candidate_texts) == 0:
            raise ValueError("Knowledge base has no candidate keywords to embed.")

        self.model = SentenceTransformer(MODEL_NAME)
        self.candidate_embeddings = self.model.encode(self.candidate_texts)

    def predict(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        if self.model is None or self.candidate_embeddings is None:
            # Lazy load on first prediction
            self.load()

        # Ensure query is properly encoded
        if isinstance(query, bytes):
            query = query.decode('utf-8')
        query = str(query).strip()

        query_embedding = self.model.encode([query])
        sims = cosine_similarity(query_embedding, self.candidate_embeddings)[0]

        # Get top_k indices
        top_indices = np.argsort(sims)[::-1][: max(1, int(top_k))]

        predictions: List[Dict[str, Any]] = []
        for idx in top_indices:
            predictions.append({
                'page_name': self.candidates[idx],
                'keyword': self.candidate_texts[idx],
                'score': float(sims[idx])
            })

        return {
            'predictions': predictions,
            'total_candidates': int(len(self.candidate_texts)),
            'method': 'cosine_similarity_sbert'
        }


service = AgriformerService(KNOWLEDGE_BASE_FILE)


def predict_agriculture_page(query: str, top_k: int = 3) -> Dict[str, Any]:
    return service.predict(query, top_k)


@app.route('/')
def index():
    return redirect('/apidocs')


@app.route('/api/predict', methods=['POST'])
def predict():
    """Main prediction endpoint using Agriformer model
    ---
    tags:
      - prediction
    consumes:
      - application/json
    produces:
      - application/json
    requestBody:
      required: true
      content:
        application/json:
          schema:
            type: object
            properties:
              query:
                type: string
                example: "நிறுவனம் விவசாயிகளுக்கு பயிர் பரிந்துரை வழங்குகிறது"
              top_k:
                type: integer
                default: 3
                minimum: 1
    responses:
      200:
        description: Prediction response
        content:
          application/json:
            schema:
              type: object
              properties:
                status:
                  type: string
                  enum: [success, error]
                query:
                  type: string
                prediction:
                  type: object
                  properties:
                    page_name:
                      type: string
                    keyword:
                      type: string
                    score:
                      type: number
                      format: float
                total_candidates:
                  type: integer
                method:
                  type: string
                timestamp:
                  type: string
                  format: date-time
            examples:
              success:
                value:
                  status: success
                  query: "நிறுவனம் விவசாயிகளுக்கு பயிர் பரிந்துரை வழங்குகிறது"
                  prediction:
                    page_name: "crop_recommendation"
                    keyword: "பயிர் பரிந்துரை"
                    score: 0.7229230403900146
                  total_candidates: 93
                  method: cosine_similarity_sbert
                  timestamp: "2025-10-29T09:20:46.689137"
    """
    try:
        data = request.get_json(silent=True) or {}
        print(f"DEBUG: Received data: {data}")
        query = data.get('query', '')
        top_k = data.get('top_k', 3)
        
        # Ensure query is properly encoded as UTF-8 string
        if isinstance(query, bytes):
            query = query.decode('utf-8')
        query = str(query).strip()
        
        print(f"DEBUG: Query: '{query}', top_k: {top_k}")

        if not query:
            return jsonify({
                'status': 'error',
                'message': 'Query parameter is required',
                'timestamp': datetime.datetime.now().isoformat()
            })

        # Use Agriformer model for prediction
        result = predict_agriculture_page(query, top_k)

        # Return only the highest scoring prediction
        best_prediction = result['predictions'][0] if result['predictions'] else None
        
        return jsonify({
            'status': 'success',
            'query': query,
            'prediction': best_prediction,
            'total_candidates': result['total_candidates'],
            'method': result['method'],
            'timestamp': datetime.datetime.now().isoformat()
        })

    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': f'Prediction failed: {str(e)}',
            'timestamp': datetime.datetime.now().isoformat()
        })


if __name__ == '__main__':
    # Optional: allow overriding host/port via env
    host = os.environ.get('HOST', '0.0.0.0')
    port = int(os.environ.get('PORT', '5000'))
    app.run(host=host, port=port)
