import pytest
import os
import sys
import py_compile

def test_dashboard_compiles_cleanly():
    """Verify that the Streamlit dashboard code compiles successfully with no syntax errors."""
    dashboard_path = "src/dashboard/app.py"
    assert os.path.exists(dashboard_path)
    
    try:
        compiled_file = py_compile.compile(dashboard_path, doraise=True)
        assert compiled_file is not None
    except py_compile.PyCompileError as e:
        pytest.fail(f"Streamlit app.py failed to compile: {e}")

def test_dashboard_imports_and_structure():
    """Verify key structure in dashboard file can be statically checked."""
    dashboard_path = "src/dashboard/app.py"
    with open(dashboard_path, "r", encoding="utf-8") as f:
        content = f.read()
        
    # Check that it contains required pages and imports
    assert "import streamlit as st" in content
    assert "def main():" in content
    assert "def draw_auth_page():" in content
    assert "def page_upload():" in content
    assert "def page_eda():" in content
    assert "def page_leaderboard():" in content
    assert "def page_predictions():" in content
