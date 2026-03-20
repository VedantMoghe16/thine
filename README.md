# thine 
> /ðʌɪn/ · *yours, archaic*

**Personal Intelligence for the high-achieving elite.** General-purpose AI answers questions you know how to ask. Thine answers questions you live through but cannot articulate. It is not an assistant; it is a co-founder for your life that remembers your arc, tracks the momentum of your relationships, and understands your emotional baseline.

![Thine UI Concept](https://img.shields.io/badge/Status-Beta-c9a96e.svg?style=flat-square) ![Python](https://img.shields.io/badge/Backend-FastAPI_&_Python-3776AB.svg?style=flat-square) ![Neo4j](https://img.shields.io/badge/Brain-Neo4j_Graph-4581C3.svg?style=flat-square) ![OpenAI](https://img.shields.io/badge/AI-GPT--4o_Realtime-412991.svg?style=flat-square)

---

## 🧠 The Philosophy
Most AI lives in a state of amnesia, resetting with every new chat window. Thine operates on a **Temporal Knowledge Graph**. It doesn't just store your text; it maps the entities in your life, tracks the velocity of your relationships, and listens ambiently to your digital environment. 

When you speak to Thine, you aren't starting from scratch. You are picking up a conversation with an entity that knows exactly what you were stressed about three weeks ago.

## ✨ Core Architecture & Features

### 1. The Neo4j Brain (Temporal Knowledge Graph)
Instead of relying on basic vector databases, Thine builds a semantic graph of your life. It maps who you interact with, how often, and the emotional subtext of those interactions.
* **Ambient Ingestion:** Hooks into your digital life (Slack webhooks, email parsers, local Whisper desktop daemons) to build context silently in the background.
* **Event-Driven Proactivity:** Backed by Redis Pub/Sub. If you have 6 back-to-back Zoom meetings, Thine's trigger engine will proactively push a message checking on your calendar fatigue.

### 2. Full-Duplex Voice Engine
A completely frictionless voice interface powered by the **OpenAI Realtime API**.
* Ultra-low latency WebSocket relay.
* Built-in client-side **Noise Gating** and strict echo cancellation to prevent AI hallucination loops.
* **Pre-injected Context:** Before the AI even says "Hello", the backend queries the Neo4j graph for your latest emails and interactions, silently slipping them into the voice prompt.

### 3. Relationship Dynamics Graph
A live, visual representation of your social ecosystem built on an HTML5 Canvas.
* Plots your key relationships on the **Circumplex Model of Emotion** (Valence vs. Arousal).
* Renders real-time "comet tails" showing the mathematical trajectory of your relationships over a 30-day baseline. 
* Detects and flags anomalies (e.g., systemic decay in communication with a co-founder).

### 4. Longitudinal Memory ("Your Story")
Thine doesn't just log chats; it acts as a psychological synthesizer. It batches your weekly data and distills it into an emotional arc, extracting:
* Your dominant emotion for the week.
* Verbatim quotes of significance.
* Key graph-synthesized decisions you made.

---

## 🛠️ Tech Stack

* **Backend:** Python, FastAPI, WebSockets
* **Database / Memory:** Neo4j (Graph DB), Redis (Event Broker)
* **AI Models:** OpenAI GPT-4o, OpenAI Realtime API (Audio-to-Audio)
* **Frontend:** Vanilla JS, HTML5 Canvas, CSS3 (No heavy frameworks, pure performance)

---

## 🚀 Getting Started

### Prerequisites
To run Thine locally, you will need:
* Python 3.10+
* A running **Neo4j** instance (Local or AuraDB)
* A running **Redis** server (`redis-server`)
* An **OpenAI API Key** with access to the Realtime API (`gpt-4o-realtime-preview`)

### Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/yourusername/thine.git](https://github.com/yourusername/thine.git)
   cd thine
Install dependencies:

Bash
pip install -r requirements.txt
Configure Environment Variables:
Create a .env file in the root directory:

Code snippet
OPENAI_API_KEY=sk-your-openai-key
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password
REDIS_URL=redis://localhost:6379
Start the background event broker (Redis):

Bash
# In a separate terminal window
redis-server
Run the Thine engine:

Bash
uvicorn main:app --reload --port 8000
Access the UI:
Open your browser and navigate to http://127.0.0.1:8000

🔒 Privacy & Architecture
Thine is designed for high-achievers who deal with highly sensitive intellectual property and personal data. By relying heavily on local ambient ingestion and a private Neo4j graph, the data structure remains entirely under the user's control. (Note: Audio/Text processing currently utilizes OpenAI's secure API endpoints).