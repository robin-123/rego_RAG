from unsloth import FastLanguageModel
from transformers import TextStreamer
import re
import json

class RegoGenerator:
    def __init__(self):
        # Load the pre-trained LLM model (Llama-3-8B in this case)
        self.llm_model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name="unsloth/mistral-7b-instruct-v0.3-bnb-4bit",
            max_seq_length=2048,
            dtype=None,
            load_in_4bit=True,
            device_map="auto"
        )

        # Set up the tokenizer for streaming
        FastLanguageModel.for_inference(self.llm_model)
        self.streamer = TextStreamer(self.tokenizer)

    def generate_rego(self, prompt):
        # Step 1: Tokenize the prompt and move to GPU
        inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda")

        # Step 2: Generate output (Rego policy)
        output_ids = self.llm_model.generate(
            **inputs,
            max_new_tokens=256,  # Adjust as needed
            do_sample=False,  # Set to True for more variability in the output
            temperature=0.7,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        # Step 3: Decode the output
        output_text = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)

        # Step 4: Clean up the output (remove the original prompt)
        generated_response = output_text.replace(prompt, "").strip()

        # Step 5: Print the final Rego policy
        #print("\n--- Final Rego Policy ---\n", generated_response)
        return generated_response

    def generate_rego_prompt(self, context, response_template):
        return f"""
    You are an expert Rego policy generator.

    Below is a Rego policy template with placeholders like <Vendor>, <MOType>, <attribute>, <Operation>, and <Value>:

    {response_template}

    Replace the placeholders using the values provided below:

    {context}

    Strictly follow the below instructions.
    Instructions:
    - Only return the final Rego policy code with correct indentation.
    - Follow the template strictly. There should be only one input.vendor in the rego code.
    - Do not include any explanation or extra text after rego policy.
    - Do not hallucinate any values from context. Use as such.
    - Do not add double quotes around boolean values - true or false.
    - Do not use single quotes. Use only double quotes for strings.
    - Strictly Use the template as such in the code. Do not add any extra text like and(&&), or(||), not.
    - Output should contain only one rego policy code.
    - Add flower brackets after allow if and at the end as in template.
    - Do not repeat or add extra lines.
    - End the output with *****.
    """.strip()

    def generate_generic_rego_prompt(self, context, response_template):
        return f"""
    You are an expert Rego policy generator.

    Below is a Rego policy template with placeholders like <attribute>:

    {response_template}

    Replace the placeholders using the values provided below:

    {context}

   Strictly follow the below instructions.
Instructions:
- Only return the final Rego policy code with correct indentation.
- Follow the template strictly.
- Rego code should start with package.
- Do not include any explanation or extra text after rego policy.
- Do not hallucinate any values from context. Use only the attributes explicitly provided in context.
- Output should contain only one rego policy code.
- Do not add any input.
- Simply generate rego replacing only the attributes from context.
- Add flower brackets after allow if and at the end as in template.
- Do not repeat or add extra lines.
- End the output with *****.
- IMPORTANT: All equality conditions for the provided parameters must be placed inside a **single** `cell_obj contains obj if {{ ... }}` block.
    Example:
        input.<Fullname> == obj["<Attribute>"]
- Do not generate multiple `cell_obj contains obj if` blocks.
- If only one parameter is provided, generate exactly one equality condition line inside the block.
- If multiple parameters are provided, generate multiple equality condition lines, one per parameter, inside the same block.



    """.strip()
    
    def generate_json(self, prompt: str, max_retries: int = 3) -> str:
        """Generate JSON response with Mistral - optimized for strict JSON output."""
        
        # Craft a highly explicit JSON-only prompt
        json_system_prompt = """You are a precise JSON generator. You must respond with ONLY valid JSON.
Rules:
1. No markdown, no code blocks, no explanation
2. Only output the JSON object
3. Ensure all quotes are properly escaped
4. No trailing commas
5. No comments in the JSON"""

        json_prompt = f"""{json_system_prompt}

{prompt}

Return your response as a single valid JSON object. Example:
{{"score": 0.85, "reason": "Your explanation here"}}

JSON:"""
        
        for attempt in range(max_retries):
            try:
                # Generate using your existing model
                response = self.generate_rego(json_prompt)
                
                # Extract and clean the response
                cleaned = self._extract_and_clean_json(response)
                
                # Validate it's proper JSON
                json.loads(cleaned)
                
                return cleaned
                
            except (json.JSONDecodeError, Exception) as e:
                if attempt < max_retries - 1:
                    # Try again with even more explicit instructions
                    json_prompt += f"\n\nPrevious attempt failed. Please generate ONLY valid JSON."
                    continue
                else:
                    # Last resort: return a minimal valid JSON
                    return '{"score": 0.5, "reason": "Unable to generate valid evaluation"}'
        
        return '{"score": 0.5, "reason": "Evaluation failed"}'
    
    def _extract_and_clean_json(self, text: str) -> str:
        """Aggressively extract and clean JSON from model output."""
        import re
        import json
        # Remove markdown code blocks
        text = re.sub(r'```json\s*', '', text)
        text = re.sub(r'```\s*', '', text)
        
        # Remove any text before first {
        start_idx = text.find('{')
        if start_idx != -1:
            text = text[start_idx:]
        
        # Remove any text after last }
        end_idx = text.rfind('}')
        if end_idx != -1:
            text = text[:end_idx + 1]
        
        # Fix common issues
        text = text.strip()
        
        return text
