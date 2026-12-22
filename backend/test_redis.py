import os
import redis

client = redis.Redis(
    host=os.getenv("REDIS_HOST", "localhost"),
    port=int(os.getenv("REDIS_PORT", 6379)),
    password=os.getenv("REDIS_PASSWORD"),  # None if not set
    decode_responses=True,
    socket_connect_timeout=5,
    socket_timeout=5,
)

try:
    print("Redis response:", client.ping())

    client.set("connection_test", "Hello from Windows VS Code", ex=60)  # expires in 60s
    print("Stored value:", client.get("connection_test"))

except redis.AuthenticationError:
    print("Authentication failed: check your Redis password.")
except redis.ConnectionError as error:
    print("Could not connect to Redis. Is the server running?", error)
except redis.TimeoutError as error:
    print("Redis timed out:", error)
except redis.RedisError as error:
    print("Redis error:", error)
finally:
    client.close()