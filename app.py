import os, glob, joblib, pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE, "models/model.joblib"))
app = FastAPI(title="Term Deposit Predictor")
app.mount("/outputs", StaticFiles(directory=os.path.join(BASE, "outputs")), name="outputs")

class Customer(BaseModel):
    age: int = 35
    job: str = "management"
    marital: str = "married"
    education: str = "tertiary"
    default: str = "no"
    balance: float = 1500
    housing: str = "yes"
    loan: str = "no"
    contact: str = "cellular"
    day: int = 15
    month: str = "may"
    campaign: int = 1
    pdays: int = -1
    previous: int = 0
    poutcome: str = "unknown"

@app.post("/predict")
def predict(c: Customer):
    d = pd.DataFrame([c.model_dump()])
    d["contacted_before"] = (d.pdays != -1).astype(int)
    d["has_debt"] = ((d.housing == "yes") | (d.loan == "yes")).astype(int)
    d["negative_balance"] = (d.balance < 0).astype(int)
    score = float(model.predict_proba(d)[0, 1])
    return {"will_subscribe": score >= 0.5, "score": round(score, 3)}

@app.get("/", response_class=HTMLResponse)
def dashboard():
    table = pd.read_csv(os.path.join(BASE, "outputs/model_comparison.csv")).to_html(index=False)
    imgs = "".join(f'<img src="outputs/{os.path.basename(p)}" style="max-width:100%">'
                   for p in sorted(glob.glob(os.path.join(BASE, "outputs/*.png"))))
    form = """<h2>Try a prediction</h2>
    Age <input id="age" type="number" value="35"> Balance <input id="balance" type="number" value="1500">
    Previous campaign <select id="poutcome"><option>unknown</option><option>success</option><option>failure</option></select>
    <button onclick="go()">Predict</button> <b id="res"></b>
    <script>async function go(){const r=await fetch("predict",{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({age:+age.value,balance:+balance.value,poutcome:poutcome.value})});
    const j=await r.json();res.textContent=r.ok?(j.will_subscribe?"Likely":"Unlikely")+" (score "+j.score+")":"Check inputs"}</script>"""
    return f"<body style='font-family:sans-serif;max-width:900px;margin:auto'><h1>Dashboard</h1>{form}<h2>Models</h2>{table}{imgs}</body>"
