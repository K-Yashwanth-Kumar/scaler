from fastapi import FastAPI
from pydantic import BaseModel
from env import TelemetryEnv, DispatchAction

app = FastAPI()

# Initialize with easy mode by default for the ping test
env = TelemetryEnv("easy_telemetry") 

@app.get("/")
def health_check():
    """The automated ping check"""
    return {"status": "ok", "message": "Environment is live"}

@app.post("/reset")
def reset_env():
    """The automated reset check"""
    obs = env.reset()
    return {"observation": obs.dict()}

@app.get("/state")
def get_state():
    return env.state()

@app.post("/step")
def step_env(action: DispatchAction):
    obs, reward, done, info = env.step(action)
    return {
        "observation": obs.dict(),
        "reward": reward.dict(),
        "done": done
    }

# --- MANDATORY ENTRY POINT FOR THE GRADER ---
def main():
    import uvicorn
    uvicorn.run("server.app:app", host="0.0.0.0", port=7860)

if __name__ == "__main__":
    main()
