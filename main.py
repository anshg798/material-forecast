import os
import re
import json
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prophet import Prophet
from dotenv import load_dotenv
import httpx
import asyncio

# --- Load environment variables ---
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
SERPAPI_KEY = os.getenv("SERPAPI_KEY")

if not GROQ_API_KEY or not SERPAPI_KEY:
    raise RuntimeError("❌ Missing GROQ_API_KEY or SERPAPI_KEY in environment.")

app = FastAPI(title="AI Supply Chain Demand Forecasting", version="5.0")


# --- Input Schema ---
class ForecastRequest(BaseModel):
    material: str
    project_location: str
    tower_type: str
    substation_type: str
    tax_rate: float
    budget: float
    months_ahead: int = 3


# --- Step 1: Fetch Historical Data from GroqCloud (async) ---
async def fetch_historical_data_from_llm(material: str, project_location: str):
    """
    Fetch historical material demand using GroqCloud LLM.
    Fixed schema for 400 Bad Request errors.
    """
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    prompt = f"""
    Provide the monthly historical demand (in metric tons) for {material}
    used in Indian power grid projects near {project_location} for the past 12 months.
    Respond ONLY in strict JSON array format like:
    [
      {{"date": "2024-01-01", "demand": 120}},
      {{"date": "2024-02-01", "demand": 135}}
    ]
    No explanations or extra text.
    """

    payload = {
        "model": "llama-3.1-8b-instant",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "stream": False
    }

    async with httpx.AsyncClient(timeout=25.0) as client:
        try:
            response = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers=headers,
                json=payload,
            )
            if response.status_code != 200:
                raise HTTPException(
                    status_code=response.status_code,
                    detail=f"Groq API Error: {response.text}",
                )

            output = response.json()["choices"][0]["message"]["content"]

            # Extract JSON safely
            match = re.search(r"\[.*\]", output, re.DOTALL)
            if not match:
                raise ValueError(f"Invalid JSON in LLM output: {output[:200]}")
            data = json.loads(match.group(0))

            df = pd.DataFrame(data)
            if df.empty or "date" not in df.columns or "demand" not in df.columns:
                raise ValueError("Incomplete JSON structure from LLM.")
            return df

        except httpx.TimeoutException:
            raise HTTPException(status_code=504, detail="GroqCloud request timed out.")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"GroqCloud fetch error: {str(e)}")


# --- Step 2: Fetch Real-Time Commodity Price from SerpAPI (async) ---
async def fetch_commodity_price(material: str):
    params = {
        "engine": "google",
        "q": f"latest {material} price per ton India site:tradingeconomics.com OR site:commodity.com",
        "api_key": SERPAPI_KEY,
    }

    async with httpx.AsyncClient(timeout=15.0) as client:
        try:
            res = await client.get("https://serpapi.com/search.json", params=params)
            res.raise_for_status()
            data = res.json()
            snippet = data.get("organic_results", [{}])[0].get("snippet", "")
            match = re.search(r"(\d{4,6})", snippet)
            return float(match.group(1)) if match else 0
        except httpx.TimeoutException:
            return 0
        except Exception as e:
            print("SERPAPI Error:", e)
            return 0


# --- Step 3: Forecast Endpoint ---
@app.post("/forecast")
async def forecast_demand(req: ForecastRequest):
    """
    Generate demand forecast using live GroqCloud + SerpAPI data.
    Fully asynchronous and optimized for production.
    """
    try:
        # Run GroqCloud and SerpAPI concurrently
        historical_task = asyncio.create_task(fetch_historical_data_from_llm(req.material, req.project_location))
        price_task = asyncio.create_task(fetch_commodity_price(req.material))

        df, commodity_price = await asyncio.gather(historical_task, price_task)

        if df.empty:
            raise HTTPException(status_code=404, detail="No historical data returned from GroqCloud.")

        # Prepare Prophet model
        df["date"] = pd.to_datetime(df["date"])
        df.rename(columns={"date": "ds", "demand": "y"}, inplace=True)
        latest_date = df["ds"].max()
        months_shift = (pd.Timestamp.now().year - latest_date.year) * 12 + (pd.Timestamp.now().month - latest_date.month)
        df["ds"] = df["ds"] + pd.DateOffset(months=months_shift)

        model = Prophet(yearly_seasonality=True, seasonality_mode="multiplicative")
        model.fit(df)

        # Forecast future periods
        future = model.make_future_dataframe(periods=req.months_ahead, freq="M")
        forecast = model.predict(future)
        forecast_tail = forecast.tail(req.months_ahead)[["ds", "yhat", "yhat_lower", "yhat_upper"]]

        # Adjust for real-time price influence
        forecast_tail["yhat_adjusted"] = forecast_tail["yhat"] * (1 + (commodity_price / 1000000))

        # Construct insight
        insight = (
            f"{req.material} demand in {req.project_location} is projected to change with commodity price "
            f"₹{commodity_price}/ton, budget ₹{req.budget}, and tax {req.tax_rate}%."
        )

        return {
            "material": req.material,
            "forecast_periods": req.months_ahead,
            "forecast_data": forecast_tail.to_dict(orient="records"),
            "insight": insight,
            "source": "GroqCloud + SerpAPI (Async)",
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --- Health Check ---
@app.get("/")
def root():
    return {"message": "🚀 Real-World AI Demand Forecasting API (GroqCloud + SerpAPI Async) Running"}
