import os
import uuid
import asyncio
from typing import Dict, Any, List
from langgraph.graph import StateGraph, END
from sqlalchemy import update
from src.database import AsyncSessionLocal
from src.auth.models import Session, Dataset
from src.agents.state import PipelineState
from src.agents.understanding import DatasetUnderstandingAgent
from src.agents.cleaning import DataCleaningAgent
from src.agents.eda import EDAAgent
from src.agents.feature_engineering import FeatureEngineeringAgent
from src.agents.training import ModelTrainingAgent
from src.agents.xai import XAIAgent
from src.logger import logger

# --- NODE IMPLEMENTATIONS ---

async def run_understanding(state: PipelineState) -> PipelineState:
    """Execute Dataset Understanding stage."""
    if state.get("status") == "failed":
        return state
    logger.info(f"[LangGraph-Orchestrator] Running Understanding stage for Session: {state['session_id']}")
    try:
        agent = DatasetUnderstandingAgent()
        return await agent.run(state)
    except Exception as e:
        logger.exception(f"[LangGraph-Orchestrator] Failed during Dataset Understanding node execution.")
        state["errors"].append(f"DatasetUnderstandingNode: {str(e)}")
        state["status"] = "failed"
        return state

async def run_cleaning(state: PipelineState) -> PipelineState:
    """Execute Data Cleaning stage."""
    if state.get("status") == "failed":
        return state
    logger.info(f"[LangGraph-Orchestrator] Running Cleaning stage for Session: {state['session_id']}")
    try:
        agent = DataCleaningAgent()
        return await agent.run(state)
    except Exception as e:
        logger.exception(f"[LangGraph-Orchestrator] Failed during Data Cleaning node execution.")
        state["errors"].append(f"DataCleaningNode: {str(e)}")
        state["status"] = "failed"
        return state

async def run_eda(state: PipelineState) -> PipelineState:
    """Execute Exploratory Data Analysis (EDA) stage."""
    if state.get("status") == "failed":
        return state
    logger.info(f"[LangGraph-Orchestrator] Running EDA stage for Session: {state['session_id']}")
    try:
        agent = EDAAgent()
        return await agent.run(state)
    except Exception as e:
        logger.exception(f"[LangGraph-Orchestrator] Failed during EDA node execution.")
        state["errors"].append(f"EDANode: {str(e)}")
        state["status"] = "failed"
        return state

async def run_feature_engineering(state: PipelineState) -> PipelineState:
    """Execute Feature Engineering stage."""
    if state.get("status") == "failed":
        return state
    logger.info(f"[LangGraph-Orchestrator] Running Feature Engineering stage for Session: {state['session_id']}")
    try:
        agent = FeatureEngineeringAgent()
        return await agent.run(state)
    except Exception as e:
        logger.exception(f"[LangGraph-Orchestrator] Failed during Feature Engineering node execution.")
        state["errors"].append(f"FeatureEngineeringNode: {str(e)}")
        state["status"] = "failed"
        return state

async def run_training(state: PipelineState) -> PipelineState:
    """Execute Model Training stage."""
    if state.get("status") == "failed":
        return state
    logger.info(f"[LangGraph-Orchestrator] Running Model Training stage for Session: {state['session_id']}")
    try:
        agent = ModelTrainingAgent()
        return await agent.run(state)
    except Exception as e:
        logger.exception(f"[LangGraph-Orchestrator] Failed during Model Training node execution.")
        state["errors"].append(f"ModelTrainingNode: {str(e)}")
        state["status"] = "failed"
        return state

async def run_xai(state: PipelineState) -> PipelineState:
    """Execute SHAP/XAIAgent stage."""
    if state.get("status") == "failed":
        return state
    logger.info(f"[LangGraph-Orchestrator] Running Explainable AI (XAI) stage for Session: {state['session_id']}")
    try:
        agent = XAIAgent()
        return await agent.run(state)
    except Exception as e:
        logger.exception(f"[LangGraph-Orchestrator] Failed during XAI node execution.")
        state["errors"].append(f"XAIAgentNode: {str(e)}")
        state["status"] = "failed"
        return state

# --- CONDITIONAL ROUTER ---

def route_after_node(state: PipelineState) -> str:
    """Route to END if the state status flag marks failure, otherwise proceed downstream."""
    if state.get("status") == "failed":
        return "failed"
    return "continue"

# --- WORKFLOW DEFINITION ---

workflow = StateGraph(PipelineState)

# Add Nodes
workflow.add_node("understanding", run_understanding)
workflow.add_node("cleaning", run_cleaning)
workflow.add_node("eda", run_eda)
workflow.add_node("feature_engineering", run_feature_engineering)
workflow.add_node("training", run_training)
workflow.add_node("xai", run_xai)

# Set Entry point
workflow.set_entry_point("understanding")

# Add Conditional Edges
workflow.add_conditional_edges("understanding", route_after_node, {"failed": END, "continue": "cleaning"})
workflow.add_conditional_edges("cleaning", route_after_node, {"failed": END, "continue": "eda"})
workflow.add_conditional_edges("eda", route_after_node, {"failed": END, "continue": "feature_engineering"})
workflow.add_conditional_edges("feature_engineering", route_after_node, {"failed": END, "continue": "training"})
workflow.add_conditional_edges("training", route_after_node, {"failed": END, "continue": "xai"})
workflow.add_edge("xai", END)

# Compile Graph
orchestrator_app = workflow.compile()

# --- HELPER ACTIONS ---

async def update_db_failure(session_id: str, errors: List[str]) -> None:
    """Write errors to the session object and fail the status flag in PostgreSQL database."""
    async with AsyncSessionLocal() as db:
        async with db.begin():
            session_uuid = uuid.UUID(session_id)
            err_msg = "; ".join(errors)
            # Update session status
            await db.execute(
                update(Session)
                .where(Session.id == session_uuid)
                .values(status="failed")
            )
            logger.info(f"Failed Session: {session_id} registered in PostgreSQL. Reason: {err_msg}")

async def run_pipeline_orchestrator(session_id: str, dataset_path: str) -> PipelineState:
    """Orchestrate and execute the full async LangGraph pipeline workflow."""
    logger.info(f"[LangGraph-Orchestrator] Launching pipeline execution graph for Session ID: {session_id}")
    
    initial_state: PipelineState = {
        "session_id": session_id,
        "dataset_path": dataset_path,
        "raw_df": None,
        "cleaned_df": None,
        "eda_report": None,
        "feature_df": None,
        "problem_type": None,
        "best_model": None,
        "model_metrics": None,
        "shap_values": None,
        "mlflow_run_id": None,
        "deployment_url": None,
        "errors": [],
        "status": "running"
    }

    try:
        final_state = await orchestrator_app.ainvoke(initial_state)
        
        # Centralized check for runtime failures
        if final_state.get("status") == "failed":
            await update_db_failure(session_id, final_state["errors"])
        else:
            logger.info(f"[LangGraph-Orchestrator] Session pipeline successfully completed: {session_id}")
            
        return final_state
        
    except Exception as e:
        logger.exception(f"[LangGraph-Orchestrator] Centralized executor crash for session: {session_id}")
        await update_db_failure(session_id, [f"CentralExecutorCrash: {str(e)}"])
        initial_state["status"] = "failed"
        initial_state["errors"].append(str(e))
        return initial_state
