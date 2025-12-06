import gradio as gr
from chatbot import MultiParameterChatbot

class RegoPolicyUI:
    def __init__(self):
        self.css = "./UI/custom_styles.css"
        self.app = None
        self.chatbot_instance = None

    def initialize_chatbot(self, faiss_obj, rt, dp, gen_rego):
        """Initialize the chatbot instance."""
        if self.chatbot_instance is None:
            self.chatbot_instance = MultiParameterChatbot(faiss_obj, rt,dp, gen_rego)
        return self.chatbot_instance

    def chatbot_wrapper(self, user_input, history):
        """
        Wrapper function to integrate with Gradio interface
        """
        if not user_input.strip():
            return history, ""

        # Initialize chatbot if needed
        #chatbot = self.initialize_chatbot()

        # Get response from chatbot
        response = self.chatbot_instance.chatbot_func(user_input, history)

        # Update chat history
        history.append([user_input, response])
        return history, ""

    def clear_chat(self):
        """Clear the chat history and reset chatbot state"""
        if self.chatbot_instance:
            self.chatbot_instance.reset_conversation()
        return [], ""
    def build_ui(self):
        with gr.Blocks(css=self.css, title="Rego Policy Generator") as self.app:
            with open("./UI/custom_header.html", "r") as f:
                html_content = f.read()
            gr.HTML(html_content)
            
            with gr.Column(elem_classes="chat-container"):
                self.chatbot = gr.Chatbot(
                    label="Chat History",
                    height="50vh",
                    show_label=False,
                    container=False,
                    bubble_full_width=True,
                    show_copy_button=True
                )

            with gr.Row():
                with gr.Column(scale=4):
                    self.user_input = gr.Textbox(
                        placeholder="How may I help you?",
                        lines=1,
                        show_label=False,
                        max_lines=5
                    )
                with gr.Column(scale=1, min_width=100):
                    self.submit_btn = gr.Button("Submit", variant="primary", size="lg")
                    self.clear_btn = gr.Button("Clear", variant="secondary", size="lg")

            self.submit_btn.click(
                fn=self.chatbot_wrapper,
                inputs=[self.user_input, self.chatbot],
                outputs=[self.chatbot, self.user_input]
            )

            self.user_input.submit(
                fn=self.chatbot_wrapper,
                inputs=[self.user_input, self.chatbot],
                outputs=[self.chatbot, self.user_input]
            )

            self.clear_btn.click(
                fn=self.clear_chat,
                outputs=[self.chatbot, self.user_input]
            )
            with open("./UI/custom_body.html", "r") as f:
                html_content = f.read()
            gr.HTML(html_content)

        return self.app
        

