from pathlib import Path


def draw_graph(app):
    try:
        graph_path = Path(__file__).with_suffix(".png")
        # Ensure the path is an absolute string for the driver
        app.get_graph().draw_mermaid_png(output_file_path=str(graph_path.absolute()))
        print(f"✅ Graph saved to: {graph_path}")
    except Exception as e:
        print(f"❌ Could not guide graph: {e}")


def print_stream(stream):
    for chunk in stream:
        message = chunk["messages"][-1]
        if isinstance(message, tuple):
            print(message)
        else:
            message.pretty_print()
