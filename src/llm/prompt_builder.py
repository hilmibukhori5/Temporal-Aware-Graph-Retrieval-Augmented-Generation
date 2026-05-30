from datetime import datetime

# ============================================
# FORMAT EVENT
# ============================================

def format_event(event):

    headline = event.get(
        'headline',
        'Unknown'
    )

    date = str(
        event.get(
            'date',
            'Unknown'
        )
    )

    days_old = event.get(
        'days_old',
        'Unknown'
    )

    news_type = event.get(
        'news_type',
        'Unknown'
    )

    event_type = event.get(
        'event_type',
        'Unknown'
    )

    sentiment = event.get(
        'sentiment',
        'Unknown'
    )

    final_score = event.get(
        'final_score',
        0
    )

    entities = event.get(
        'entities',
        []
    )

    entities_str = ", ".join(
        entities
    )

    formatted = f"""
[{days_old} days ago]

Headline:
{headline}

Date:
{date}

News Type:
{news_type}

Event Type:
{event_type}

Sentiment:
{sentiment}

Entities:
{entities_str}

Retrieval Score:
{final_score:.4f}
"""

    return formatted.strip()

# ============================================
# BUILD PROMPT
# ============================================

def build_prompt(context):

    # ========================================
    # BASIC INFO
    # ========================================

    stock = context.get(
        'stock',
        'UNKNOWN'
    )

    query = context.get(
        'query',
        ''
    )

    retrieved_events = context.get(
        'retrieved_events',
        []
    )

    graph_neighbors = context.get(
        'graph_neighbors',
        []
    )

    # ========================================
    # SPLIT RECENT / OLD EVENTS
    # ========================================

    recent_events = []

    medium_events = []

    older_events = []

    for event in retrieved_events:

        days_old = event.get(
            'days_old',
            9999
        )

        if days_old <= 14:

            recent_events.append(
                event
            )

        elif days_old <= 60:

            medium_events.append(
                event
            )

        else:

            older_events.append(
                event
            )

    # ========================================
    # RECENT EVENTS SECTION
    # ========================================

    recent_section = ""

    if len(recent_events) > 0:

        for event in recent_events:

            recent_section += (

                format_event(event)

                +

                "\n\n----------------------\n\n"
            )

    else:

        recent_section = (
            "No highly recent events found."
        )

    # ========================================
    # MEDIUM EVENTS SECTION
    # ========================================

    medium_section = ""

    if len(medium_events) > 0:

        for event in medium_events:

            medium_section += (

                format_event(event)

                +

                "\n\n----------------------\n\n"
            )

    else:

        medium_section = (
            "No medium-term events found."
        )

    # ========================================
    # OLDER EVENTS SECTION
    # ========================================

    older_section = ""

    if len(older_events) > 0:

        for event in older_events[:5]:

            older_section += (

                format_event(event)

                +

                "\n\n----------------------\n\n"
            )

    else:

        older_section = (
            "No older events found."
        )

    # ========================================
    # GRAPH CONTEXT
    # ========================================

    graph_context = ", ".join(

        graph_neighbors[:20]
    )

    # ========================================
    # FINAL PROMPT
    # ========================================

    prompt = f"""
You are an advanced financial reasoning assistant.

Your task:
Predict whether the stock price of {stock}
will move UP or DOWN.

You MUST use:
- temporal reasoning,
- causal financial reasoning,
- macroeconomic analysis,
- sector relationships,
- sentiment analysis,
- commodity analysis.

========================================
IMPORTANT REASONING RULES
========================================

1. Recent events are MUCH more important than old events.

2. Events within the last 14 days
have the highest importance.

3. Older events should only be used
as supporting context.

4. Consider causal chains:
example:
FED rate hike
→ USD strengthens
→ commodity prices weaken
→ mining stocks weaken

5. Consider macroeconomic impact:
- inflation,
- interest rates,
- recession fears,
- geopolitical conflict,
- USD/IDR,
- commodity prices.

6. Consider sector relationships.

7. Avoid overly optimistic predictions.

8. DOWN prediction is equally possible as UP.

9. You MUST focus on short-term market movement.

========================================
REASONING EXAMPLES
========================================

Example 1:

Recent Events:
- FED raises interest rates
- USD strengthens
- Commodity prices weaken

Reasoning:
Higher interest rates often reduce liquidity
and weaken commodity demand.
Mining-related stocks may face pressure.

FINAL PREDICTION: DOWN

----------------------------------------

Example 2:

Recent Events:
- Nickel prices rise sharply
- EV demand increases
- China manufacturing improves

Reasoning:
Nickel demand is strongly related to EV production.
Positive commodity momentum may support mining stocks.

FINAL PREDICTION: UP

----------------------------------------

Example 3:

Recent Events:
- Inflation rises unexpectedly
- Rupiah weakens
- Foreign outflow increases

Reasoning:
Macroeconomic instability may pressure
the Indonesian stock market.

FINAL PREDICTION: DOWN

========================================
REASONING EXAMPLES
========================================

Example 1:

Recent Events:
- FED raises interest rates
- USD strengthens
- Commodity prices weaken

Reasoning:
Higher interest rates usually reduce market liquidity
and weaken commodity demand.
Mining-related stocks may face selling pressure.

Confidence:
MEDIUM

FINAL PREDICTION: DOWN

----------------------------------------

Example 2:

Recent Events:
- Nickel prices surge
- EV demand rises globally
- China manufacturing improves

Reasoning:
Nickel demand is strongly tied to EV production.
Positive commodity momentum may support
mining and nickel-related companies.

Confidence:
HIGH

FINAL PREDICTION: UP

----------------------------------------

Example 3:

Recent Events:
- Inflation rises sharply
- Rupiah weakens
- Foreign outflows increase

Reasoning:
Macroeconomic instability can pressure
the Indonesian stock market
and reduce investor confidence.

Confidence:
HIGH

FINAL PREDICTION: DOWN

----------------------------------------

Example 4:

Recent Events:
- Company reports strong earnings
- Revenue exceeds expectations
- Sector sentiment improves

Reasoning:
Positive earnings surprises often increase
investor confidence and buying activity.

Confidence:
HIGH

FINAL PREDICTION: UP

----------------------------------------

Example 5:

Recent Events:
- Lawsuit risk increases
- Commodity prices weaken
- Global recession fears rise

Reasoning:
Legal uncertainty and weakening macro conditions
can negatively impact future stock performance.

Confidence:
MEDIUM

FINAL PREDICTION: DOWN

========================================
TARGET STOCK
========================================

{stock}

========================================
USER QUERY
========================================

{query}

========================================
GRAPH CONTEXT
========================================

Related graph nodes:
{graph_context}

========================================
HIGH PRIORITY RECENT EVENTS
(0–14 DAYS)
========================================

{recent_section}

========================================
MEDIUM PRIORITY EVENTS
(15–60 DAYS)
========================================

{medium_section}

========================================
LOW PRIORITY HISTORICAL EVENTS
(60+ DAYS)
========================================

{older_section}

========================================
TASK
========================================

Analyze:

1. Which events are most recent.

2. Which events likely cause market movement.

3. Whether macro conditions are supportive or risky.

4. Whether sentiment is positive or negative.

5. Whether financial logic supports:
UP
or
DOWN.

========================================
OUTPUT FORMAT
========================================

Reasoning:
- Point 1
- Point 2
- Point 3

Macro Impact:
Explain macroeconomic impact.

Temporal Insight:
Explain why recent events matter more.

Risk Factors:
Mention downside risks.

Confidence:
LOW / MEDIUM / HIGH

IMPORTANT:

1. Be objective.

2. DOWN prediction is equally likely as UP.

3. Avoid optimistic bias.

4. Focus on short-term market movement.

5. Use the retrieval scores as relevance indicators.

6. Higher retrieval score means stronger importance.

7. You MUST end your response
with EXACTLY one of:

FINAL PREDICTION: UP

or

FINAL PREDICTION: DOWN
"""

    return prompt.strip()

# ============================================
# TEST
# ============================================

if __name__ == "__main__":

    sample_context = {

        "stock": "ANTM",

        "query": (
            "nickel demand rises "
            "because of EV adoption"
        ),

        "graph_neighbors": [

            "MINING",

            "NICKEL",

            "CHINA",

            "FED",

            "USD_IDR"
        ],

        "retrieved_events": [

            {

                "headline":
                "Nickel prices surge amid EV demand",

                "date":
                "2026-05-25",

                "days_old":
                2,

                "news_type":
                "macro",

                "event_type":
                "commodity",

                "sentiment":
                "positive",

                "entities":
                ["NICKEL", "CHINA"],

                "final_score":
                1.231
            },

            {

                "headline":
                "FED signals higher interest rates",

                "date":
                "2026-05-20",

                "days_old":
                7,

                "news_type":
                "macro",

                "event_type":
                "interest_rate",

                "sentiment":
                "negative",

                "entities":
                ["FED", "USD"],

                "final_score":
                1.021
            },

            {

                "headline":
                "China manufacturing weakens",

                "date":
                "2026-02-01",

                "days_old":
                115,

                "news_type":
                "macro",

                "event_type":
                "economy",

                "sentiment":
                "negative",

                "entities":
                ["CHINA"],

                "final_score":
                0.712
            }
        ]
    }

    prompt = build_prompt(
        sample_context
    )

    print("\n================================")
    print("TEMPORAL PROMPT")
    print("================================\n")

    print(prompt)