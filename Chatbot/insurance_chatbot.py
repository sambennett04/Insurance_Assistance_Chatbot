import openai
import getpass
import os
from langchain.chat_models import init_chat_model
from langchain_openai import OpenAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain import hub
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import MessagesState, StateGraph
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage
from langgraph.prebuilt import ToolNode
from langgraph.graph import END
from langgraph.prebuilt import tools_condition
from langgraph.checkpoint.memory import MemorySaver

#please install langchain_openai, langchain_community, langgrahp and pypdf
#you may also use the installation command found in the RAG chatbot tutorial linked in my project pdf


#getting openai api key from user
if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = getpass.getpass("Enter API Key for OpenAI: ")

#selecting chat model
#the user can choose between using the base gpt-4o-min and using a gpt-4o-mini fine tuned on Bitext-insurance-llm-chatbot-training-dataset
#to create the fine tuned gpt-4o-mini, please follow the guide I provided along with my project
while(1):
    model_choice = input("\nWould you like to use standard gpt-4o-mini or the fine tuned gpt-4o-mini? Enter '1' for standard or '2' for fine tuned.\n")
    if (model_choice == "1"):
        llm = init_chat_model("gpt-4o-mini", model_provider="openai")
        break
    elif (model_choice == "2"):
        ft_id = input("Please copy your unique fine tuned model id and paste it here:")
        llm = init_chat_model(ft_id, model_provider="openai")
        break
    else:
        print("\ninvalid option, please pick again.\n")

#selecting embeddings model
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

#select vector store
vector_store = InMemoryVectorStore(embeddings)

#loading inssurance documents for vector store
loader = PyPDFLoader("/Users/sambennett/Desktop/ULLM_FINAL_PROJECT/Chatbot/All_State_Sample_Car_Inssurance_PDF.pdf")

docs = loader.load()

#print(docs[0])

#text splitting splits documents using a parameterized list of characters which is ["\n\n", "\n", " ", ""]
#tries to keep all paragraphs then sentences then words together as long as possible
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
all_splits = text_splitter.split_documents(docs)

#index chunks
_ = vector_store.add_documents(documents=all_splits)

#we will represent the state of our RAG application using a sequence of messages including:
#user input, vector store query, retrieved documents form vector store and final response to user
#state model using lang graph
graph_builder = StateGraph(MessagesState)

#here, we make document retrieval functionality into a tool
#tools are a way to encapsulate a function and its schema
#tools can be passed to LLms to allow the model to request the execution fo a specific function with specific inputs (tool-calling)
#making the retrieval step into a tool allows us to build querries in which user chat history is included
@tool(response_format="content_and_artifact")
def retrieve(query: str):
    """retrieve information related to a query"""
    #retrieve top k documents using the vector similarity between query and vector store documents
    retrieved_docs = vector_store.similarity_search(query, k=2)
    serialized = "\n\n".join(
        (f"Source: {doc.metadata}\n" f"Content: {doc.page_content}")
        for doc in retrieved_docs
    )

    return serialized, retrieved_docs

#Our graph consists of 3 nodes
#one node that takes user input, and either generates a query for the retriever or responds directly
#Note: the model would respond directly to messages like greetings where no knowledge is being asked of it
#one node for the retriever tool that executes the retrieval step
#one node that generates the final response using the retrieved context

#Step 1: Generate an AIMessage that may include a tool-call to be sent
#we will use this to either query the vector store or to generate a response to the user based on conversation context
def query_or_response(state: MessagesState):
    """Generate tool call for retrieval or response."""
    llm_with_tools = llm.bind_tools([retrieve])
    response = llm_with_tools.invoke(state["messages"])
    # MessagesState appends messages to state instead of overwriting
    return {"messages": [response]}


#Step 2: Execute the retrieval
tools = ToolNode([retrieve])

#Step 3: Generate a response using the retrieved content
def generate(state: MessagesState):
    """Generate answer."""
    #Get generated ToolMessages
    recent_tool_messages = []
    for message in reversed(state["messages"]):
        if message.type == "tool":
            recent_tool_messages.append(message)
        else:
            break
    tool_messages = recent_tool_messages[::-1] #reverse recent_tool_messages (these are the recent retrieved documents)

    #Format into prompt
    docs_content = "\n\n".join(doc.content for doc in tool_messages)
    
    #this prompt establishes the role that the LLM is being used for question and answering and then gives it the content for generation
    #the content contains all the previous tool messages (current query and returned vector store documents aswell as historical data from the conversation)
    
    system_message_content = (
        "You are an assistant for question-answering tasks. "
        "Use the following pieces of retrieved context to answer "
        "the question. If you don't know the answer, say that you "
        "don't know. Use three sentences maximum and keep the "
        "answer concise."
        "\n\n"
        f"{docs_content}"
    )

    conversation_messages = [
        message
        for message in state["messages"]
        if message.type in ("human", "system")
        or (message.type == "ai" and not message.tool_calls)
    ]
    #compose prompt of previous system messages (messages from all nodes of our graph)
    prompt = [SystemMessage(system_message_content)] + conversation_messages
    
    #Send prompt to LLM and get output
    response = llm.invoke(prompt)
    return {"messages": [response]}

#compile application into single graph object (.ie connecting our methods which represents are steps of the app)
#query_or_response: for querrying or retrieving from vector store
#tools:for our tool that the LLM uses for retrieval from the vector store or quick response
#generate: the final step in our process where we create a prompt for generation compiled of conversation history, user prompt and vector store related documents
graph_builder.add_node(query_or_response)
graph_builder.add_node(tools)
graph_builder.add_node(generate)

graph_builder.set_entry_point("query_or_response")

#this allows the first step to bypass document retrieval for general greetings when the graph notices that there wasn't a tool call for retrieval
graph_builder.add_conditional_edges(
    "query_or_response",
    tools_condition,
    {END: END, "tools": "tools"},
)
graph_builder.add_edge("tools", "generate")
graph_builder.add_edge("generate", END)

#graph = graph_builder.compile()

#Adding memory to our chatbot
#To add memory to our chatbot we will leverage a langraphs built in persistence layer
#We will use a checkpoint (a saved snapshot of the graph) at the end of each message with the bot, so it can remeber the context of our conversation for the next user prompt
memory = MemorySaver() #object used to mainatin conversation histroy in a memory buffer
graph = graph_builder.compile(checkpointer=memory) #everytime prompt and response from user/llm is saved in the memory buffer and then in future calls to the LLM this buffer is passed as conversation history along with the user prompt to guide LLM response

config = {"configurable": {"thread_id": "abc123"}}


#Testing
while (True):
    input_message = input("\nWrite your question here or 'q' to quit: ")

    if (input_message == "q"):
        break

    #.stream returns an iterator that yields steps in the execution of a LangGraph
    #Each step representas a node or edge being evaluated
    for output in graph.stream(
        #first line represents the prompt/input to the LLM
        #by setting stream_mode to values, only values are reurned by the iterator not metadata
        {"messages": [{"role": "user", "content": input_message}]},
        stream_mode="values",
        config=config,
    ):
        #this extracts the output of each step and prints it
        output["messages"][-1].pretty_print()