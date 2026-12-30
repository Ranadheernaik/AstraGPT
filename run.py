import uvicorn

from astragpt import config

if __name__ == "__main__":
    print(f"AstraGPT is starting on http://{config.HOST}:{config.PORT}")
    uvicorn.run("astragpt.app:app", host=config.HOST, port=config.PORT)
