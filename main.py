from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from model import AssetPredictor

app = FastAPI(title="Market Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Initialisation unique (cache mémoire)
PREDICTORS = {
    "Bitcoin": AssetPredictor("BTC-USD"),
    "Ethereum": AssetPredictor("ETH-USD"),
    "Google": AssetPredictor("GOOGL"),
    "Tesla": AssetPredictor("TSLA"),
    "Apple": AssetPredictor("AAPL"),
}

@app.get("/predict")
def predict_all():
    try:
        response = {}

        for name, predictor in PREDICTORS.items():
            result = predictor.predict()

            # Historique limité (120 derniers jours)
            history = predictor.data.tail(120)

            market_data = [
                {
                    "date": str(index.date()),
                    "prix": float(row["Close"])
                }
                for index, row in history.iterrows()
            ]

            market_data.append({
                "date": "Demain",
                "prix": result["price_tomorrow"]
            })

            recommendation = (
                "Acheter" if result["trend"] == "HAUSSIER" else
                "Vendre" if result["trend"] == "BAISSIER" else
                "Ne rien faire"
            )

            response[name] = {
                "predictions": result,
                "marketData": market_data,
                "recommendation": recommendation
            }

        return response

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur lors de la prédiction: {str(e)}"
        )
