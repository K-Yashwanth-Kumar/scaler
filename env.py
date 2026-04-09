from pydantic import BaseModel, Field
from typing import Literal, Dict, Any, Tuple
import uuid

# --- SPACES ---
class TelemetryObservation(BaseModel):
    event_id: str
    speed_kmh: float = Field(description="Speed of the device before the event.")
    g_force: float = Field(description="Maximum impact force recorded in Gs.")
    rapid_deceleration: bool = Field(description="True if speed dropped by >40kmh in 2 seconds.")
    is_done: bool = Field(default=False)

class DispatchAction(BaseModel):
    incident_status: Literal["normal", "minor_crash", "severe_crash"]
    dispatch_required: Literal["none", "tow_truck", "ambulance", "police_and_ambulance"]

class DispatchReward(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    feedback: str

# --- ENVIRONMENT ---
class TelemetryEnv:
    def __init__(self, task_level: str = "easy_telemetry"):
        self.task_level = task_level
        self.current_state = None
        
        # The 3 Tasks (Physics-based scenarios)
        self.datasets = {
            "easy_telemetry": {
                "speed": 85.0, "g_force": 12.5, "decel": True, # Massive crash
                "ans_status": "severe_crash", "ans_dispatch": "police_and_ambulance"
            },
            "medium_telemetry": {
                "speed": 5.0, "g_force": 2.1, "decel": False, # Dropped phone while walking
                "ans_status": "normal", "ans_dispatch": "none"
            },
            "hard_telemetry": {
                "speed": 110.0, "g_force": 0.8, "decel": True, # Hard braking, NO impact
                "ans_status": "normal", "ans_dispatch": "none"
            }
        }

    def reset(self) -> TelemetryObservation:
        data = self.datasets.get(self.task_level, self.datasets["easy_telemetry"])
        self.current_state = {
            "id": str(uuid.uuid4())[:8],
            "data": data,
            "expected": data
        }
        return TelemetryObservation(
            event_id=self.current_state["id"],
            speed_kmh=data["speed"],
            g_force=data["g_force"],
            rapid_deceleration=data["decel"]
        )

    def state(self) -> Dict[str, Any]:
        return {"current_event_id": self.current_state["id"] if self.current_state else None}

    def step(self, action: DispatchAction) -> Tuple[TelemetryObservation, DispatchReward, bool, Dict]:
        expected = self.current_state["expected"]
        score = 0.0
        feedback_msgs = []

        # Grader Logic
        # 1. Status Check (Worth 0.5)
        if action.incident_status == expected["ans_status"]:
            score += 0.5
            feedback_msgs.append("Correct incident classification.")
        else:
            feedback_msgs.append(f"Failed classification. Expected {expected['ans_status']}.")

        # 2. Dispatch Check (Worth 0.5)
        if action.dispatch_required == expected["ans_dispatch"]:
            score += 0.5
            feedback_msgs.append("Perfect dispatch protocol.")
        elif action.incident_status == "severe_crash" and action.dispatch_required == "ambulance":
            score += 0.25 # Partial credit: sent medical, but forgot police
            feedback_msgs.append("Partial dispatch: missing police unit.")

        # STRICT PHASE 2 COMPLIANCE: Cap between 0.01 and 0.99
        final_score = round(min(max(score, 0.01), 0.99), 2)
        
        done = True 
        data = self.current_state["data"]
        obs = TelemetryObservation(
            event_id=self.current_state["id"], 
            speed_kmh=data["speed"], g_force=data["g_force"], 
            rapid_deceleration=data["decel"], is_done=True
        )
        reward = DispatchReward(score=final_score, feedback=" ".join(feedback_msgs))
        
        return obs, reward, done, {}