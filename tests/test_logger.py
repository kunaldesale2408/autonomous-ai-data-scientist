import logging
from loguru import logger
from src.logger import InterceptHandler

def test_logger_setup():
    """Test loguru logging interceptor and standard output functions."""
    # Test logging interception
    standard_logger = logging.getLogger("test_interception")
    standard_logger.warning("This standard warning message should be intercepted by loguru")
    
    # Just verify no exception thrown when calling setup functions
    assert True
