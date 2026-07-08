from slowapi import Limiter
from slowapi.util import get_remote_address

# Share single limiter instance to prevent circular imports
limiter = Limiter(key_func=get_remote_address)
