import os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED","False")
from stone.ui import build_ui as create_app
from stone.archive import STORE, PDF

if __name__ == "__main__":
    ui=create_app()
    version=(STORE/"CURRENT").read_text("utf8").strip()
    ui.queue().launch(server_name="127.0.0.1",server_port=int(os.environ.get("MANUAL_PORT",7865)),
                      allowed_paths=[str(STORE/version/"figures"),str(PDF)],
                      inbrowser=os.environ.get("MANUAL_OPEN")=="1",show_error=False)
