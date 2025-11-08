from datetime import datetime


def get_base_knowledge(key=""):
    knowledge = ""
    current_time = datetime.now().strftime("%B %d, %Y %H:%M:%S")
    knowledge += f"Current time: {current_time}"
    return knowledge
