import ollama

from src.retrieval.retrieve_context import (
    build_context
)

from src.llm.prompt_builder import (
    build_prompt
)

# ============================================
# EXTRACT FINAL PREDICTION
# ============================================

def extract_prediction(
    response_text
):

    text = response_text.upper()

    # ========================================
    # STRICT PARSING
    # ========================================

    if (
        "FINAL PREDICTION: UP"
        in text
    ):

        return 1

    elif (
        "FINAL PREDICTION: DOWN"
        in text
    ):

        return 0

    # ========================================
    # FALLBACK
    # ========================================

    elif "DOWN" in text:

        return 0

    elif "UP" in text:

        return 1

    else:

        return None

# ============================================
# LLM INFERENCE
# ============================================

def run_reasoning_pipeline(

    stock,

    query
):

    # ========================================
    # RETRIEVE CONTEXT
    # ========================================

    print("\nRetrieving context...")

    context = build_context(

        stock=stock,

        query=query,

        top_k=10,

        radius=2
    )

    # ========================================
    # BUILD PROMPT
    # ========================================

    print("\nBuilding prompt...")

    prompt = build_prompt(
        context
    )

    print("\n================================")
    print("PROMPT")
    print("================================")

    print(prompt)

    # ========================================
    # LLM INFERENCE
    # ========================================

    print("\nRunning LLM reasoning...")

    response = ollama.chat(

        model='llama3',

        messages=[

            {
                'role': 'system',

                'content': (

                    "You are a financial reasoning assistant "
                    "specialized in stock movement prediction "
                    "using financial events and graph context."
                )
            },

            {
                'role': 'user',

                'content': prompt
            }
        ]
    )

    # ========================================
    # GET RESPONSE
    # ========================================

    result = response[
        'message'
    ][
        'content'
    ]

    # ========================================
    # PRINT RESPONSE
    # ========================================

    print("\n================================")
    print("LLM REASONING OUTPUT")
    print("================================")

    print(result)

    # ========================================
    # EXTRACT PREDICTION
    # ========================================

    prediction = extract_prediction(
        result
    )

    print("\n================================")
    print("EXTRACTED PREDICTION")
    print("================================")

    print(prediction)

    # ========================================
    # RETURN STRUCTURED OUTPUT
    # ========================================

    return {

        'prediction':
        prediction,

        'response':
        result
    }

# ============================================
# MAIN
# ============================================

if __name__ == "__main__":

    stock = "ANTM"

    query = (
        "harga nikel naik "
        "karena insentif EV"
    )

    output = run_reasoning_pipeline(

        stock=stock,

        query=query
    )

    print("\n================================")
    print("FINAL OUTPUT")
    print("================================")

    print(output)