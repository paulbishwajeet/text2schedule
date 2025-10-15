# Text2Schedule: An AI-Powered Appointment Booking Bot

Text2Schedule is an intelligent, conversational AI agent that allows users to book appointments via SMS. This application leverages the power of large language models (LLMs) to understand natural language, manage conversation history, and interact with a booking system.

## Features

- **Natural Language Understanding:** Communicate with the bot in plain English to book, and query appointments.
- **Conversational Memory:** The bot remembers past interactions to provide a seamless and context-aware experience.
- **Tool Integration:** The agent can use tools to check appointment availability and book new appointments.
- **Dockerized:** The entire application and its database are containerized for easy setup and deployment.

## Architecture

The application is built with a modern Python stack and is composed of the following key components:

- **FastAPI:** A high-performance web framework used to create the API endpoint for receiving SMS messages.
- **LangChain & LangGraph:** A framework for developing applications powered by language models. LangGraph is used to create a robust, stateful agent.
- **SQLAlchemy:** A SQL toolkit and Object-Relational Mapper (ORM) for interacting with the PostgreSQL database.
- **ChromaDB:** A vector store used to save and retrieve conversation history for semantic search, giving the agent a long-term memory.
- **PostgreSQL:** A relational database for storing customer information, appointments, and conversation history.
- **Docker:** The application is fully containerized using Docker and Docker Compose, ensuring a consistent environment for development and production.

### How It Works

1.  **SMS Reception:** The FastAPI server listens for incoming SMS messages on the `/sms` endpoint (configured to work with services like Twilio).
2.  **Agent Invocation:** The message is passed to a LangGraph agent.
3.  **Stateful Processing:** The agent retrieves the customer's conversation history from the database, uses the LLM to understand the user's intent, and decides whether to use a tool.
4.  **Tool Execution:** The agent can use the following tools:
    - `get_relevant_history`: Retrieves relevant past messages from the ChromaDB vector store.
    - `check_availability`: Checks for available appointment slots.
    - `book_appointment`: Books an appointment for the user.
5.  **Response Generation:** The agent generates a natural language response.
6.  **SMS Reply:** The response is sent back to the user via SMS.

## Getting Started

### Prerequisites

- Docker and Docker Compose
- Python 3.9+
- An OpenAI API key

### Setup

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/text2schedule.git
    cd text2schedule
    ```

2.  **Configure environment variables:**
    - Create a `.env` file by copying the example file:
      ```bash
      cp .env.example .env
      ```
    - Edit the `.env` file and add your OpenAI API key:
      ```
      OPENAI_API_KEY="your-openai-api-key"
      ```

3.  **Build and run the application:**
    ```bash
    docker-compose up --build
    ```
    This will start the FastAPI backend service and the PostgreSQL database. The API will be available at `http://localhost:8000`.

### Usage

To interact with the bot, you will need to configure a service like Twilio to send SMS messages to the `/sms` endpoint of the running application. You will likely need to use a tool like [ngrok](https://ngrok.com/) to expose your local server to the internet.

Once configured, you can send an SMS to your Twilio number, and the bot will respond.

## Project Structure

```
.
├── agent.py              # Core agent logic using LangGraph
├── database.py           # SQLAlchemy database setup
├── docker-compose.yml    # Docker Compose configuration
├── Dockerfile            # Dockerfile for the backend service
├── main.py               # FastAPI application entrypoint
├── models.py             # SQLAlchemy database models
├── requirements.txt      # Python dependencies
└── chroma_db/            # Directory for ChromaDB vector store data
```
