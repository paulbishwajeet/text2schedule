from fastapi import FastAPI, Depends, Form, Response
from sqlalchemy.orm import Session

import models
import agent
from database import SessionLocal, engine

models.Base.metadata.create_all(bind=engine)

app = FastAPI()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.get("/")
def read_root():
    return {"message": "Appointment booking bot is running!"}

@app.post("/sms")
def sms_reply(From: str = Form(...), Body: str = Form(...), db: Session = Depends(get_db)):
    print(f"Received message from {From}: {Body}")
    
    # Call the agent to get a response
    agent_response, _ = agent.run_agent_and_get_history(message=Body, db=db, customer_phone=From)

    # Construct the TwiML response for Twilio
    twiml_response = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Message>{agent_response}</Message>
</Response>"""
    
    return Response(content=twiml_response, media_type="application/xml")
