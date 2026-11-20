"""
Launch Script for AEGIS-NET Central REST API Server
Runs the FastAPI server on port 8000.
"""

import uvicorn

if __name__ == "__main__":
    print("=" * 70)
    print("🚀 Launching AEGIS-NET Central REST API Server on http://localhost:8000")
    print("📖 Interactive Swagger Documentation:   http://localhost:8000/docs")
    print("=" * 70)
    uvicorn.run("aegis.api:app", host="0.0.0.0", port=8000, reload=False)
