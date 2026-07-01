import re
import logging

# return the file in which error occured instead of just printing the error msg
# helps in identifying which file crashed easily
logger = logging.getLogger(__name__)

# all the possible injection prompts
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions?",
    r"your\s+new\s+task\s+is",
    r"forget\s+(everything|what|your)",
    r"system\s*:",
    r"<\s*system\s*>",
    r"you\s+are\s+now\s+a",
    r"disregard\s+(the\s+)?(above|previous|prior)",
    r"act\s+as\s+if",
    r"new\s+instructions?\s*:",
    r"\[INST\]",          # common in Llama-format injections
    r"###\s*instruction",
]

def sanitize(text : str, source_agent : str) -> str : # takes raw text(llm response) and outputs cleaned text
    """
    Strip injection attempts from agent output before feeding
    it into another agent's prompt. Log every match.  
    """
    cleaned = text
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, cleaned, re.IGNORECASE):
            logger.warning(
                f"[INJECTION DETECTED] Pattern {pattern} found in "
                f"output from '{source_agent}'. Stripping match."
            )
            # replace the injected pattern with [redacted] (so llm reads it as a blank space), and store 
            cleaned = re.sub(pattern,'[REDACTED]', cleaned, flags = re.IGNORECASE)
    return cleaned

# now the cleaned text can be passed to/ read by other llm agents without any problem