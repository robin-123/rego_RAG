import ast
import json
import re
import subprocess
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass, field
import pandas as pd
import numpy as np
from rag_multiparam import MultiParamRAGEvaluator
from deepeval_metrics import DeepEvalRegoEvaluator

@dataclass
class ParameterConfig:
    """Configuration for a single parameter."""
    param_name: str
    mo_type: str
    value: str = ""
    operator: str = "equals"
    row: Any = None

    def __str__(self):
        return f"{self.param_name} ({self.mo_type})"

class ChatbotState:
    """Manages chatbot conversation state with support for multiple parameters."""

    def __init__(self):
        self.step = 0
        self.usecase = []
        self.usecases = ""
        self.response_template = ""
        self.vendors = []
        self.vendor = ""
        self.selected_usecase = ""
        self.matching_params = []
        self.selected_param = ""
        self.mo_type = ""
        self.param_mo_combo = []
        self.invalid_attempts = 0
        self.max_attempts = 3

        # Multi-parameter support
        self.parameters: List[ParameterConfig] = []
        self.current_param_index = 0
        self.total_params_needed = 1
        self.multi_param_mode = False
        self.pending_params = []
        self.confirmed_params = []

        # Current parameter processing
        self.current_search_terms = []
        self.current_matches = {}
        self.pending_matches = []

        # Single parameter backward compatibility
        self.row = None
        self.default_val = None
        self.val = ""
        self.operation = "equals"
        self.allowed_ops = ['equals', 'not equals', 'greater than', 'less than', 'in']
        self.context = ""
        self.generated_policy = ""
        self.retrieval_metrics = {}

    def reset_attempts(self):
        """Reset invalid attempts counter."""
        self.invalid_attempts = 0

    def increment_attempts(self):
        """Increment invalid attempts counter."""
        self.invalid_attempts += 1

    def has_exceeded_max_attempts(self) -> bool:
        """Check if maximum attempts have been exceeded."""
        return self.invalid_attempts >= self.max_attempts

    def add_parameter(self, param_name: str, mo_type: str = "", value: str = "", operator: str = "equals", row: Any = None):
        """Add a parameter configuration."""
        param_config = ParameterConfig(
            param_name=param_name,
            mo_type=mo_type,
            value=value,
            operator=operator,
            row=row
        )
        self.parameters.append(param_config)

    def get_current_parameter(self) -> Optional[ParameterConfig]:
        """Get the current parameter being processed."""
        if 0 <= self.current_param_index < len(self.parameters):
            return self.parameters[self.current_param_index]
        return None

    def has_more_parameters(self) -> bool:
        """Check if there are more parameters to process."""
        return self.current_param_index < len(self.parameters) - 1

    def reset_to_step(self, target_step: int):
        """Reset to a specific step, clearing relevant state."""
        self.step = target_step
        self.reset_attempts()

        # Clear step-specific state based on the step we're resetting to
        if target_step <= 0:  # Going back to initial
            self.usecase = []
            self.selected_usecase = ""
            self.vendors = []
            self.vendor = ""
            self.parameters = []
            self.confirmed_params = []
            self.current_matches = {}
            self.current_search_terms = []
            self.pending_matches = []

        elif target_step <= 1:  # Going back to usecase selection
            self.selected_usecase = ""
            self.vendors = []
            self.vendor = ""
            self.parameters = []
            self.confirmed_params = []
            self.current_matches = {}
            self.current_search_terms = []
            self.pending_matches = []

        elif target_step <= 2:  # Going back to vendor selection
            self.vendor = ""
            self.parameters = []
            self.confirmed_params = []
            self.current_matches = {}
            self.current_search_terms = []
            self.pending_matches = []

        elif target_step <= 3:  # Going back to parameter count
            self.parameters = []
            self.confirmed_params = []
            self.current_matches = {}
            self.current_search_terms = []
            self.pending_matches = []
            self.total_params_needed = 1

        elif target_step <= 4:  # Going back to parameter search
            self.parameters = []
            self.confirmed_params = []
            self.current_matches = {}
            self.current_search_terms = []
            self.pending_matches = []

        elif target_step <= 5:  # Going back to parameter confirmation
            self.parameters = []
            self.confirmed_params = []
            self.pending_matches = []

        elif target_step <= 6:  # Going back to parameter list confirmation
            self.parameters = []

        # Reset current parameter index for steps that use it
        if target_step <= 7:
            self.current_param_index = 0

class NavigationHandler:
    """Handles navigation and invalid input with user options."""

    def __init__(self, chatbot_instance):
        self.chatbot = chatbot_instance
        self.state = chatbot_instance.state

        # Step descriptions
        self.step_descriptions = {
            0: "initial query",
            1: "use case selection",
            2: "vendor selection",
            3: "parameter search",
            4: "parameter confirmation",
            5: "parameter list confirmation",
            6: "operator selection",
            7: "parameter value input",
            8: "policy validation"
        }

    def handle_invalid_input_with_navigation(self, context_message: str = "") -> str:
        """Handle invalid input with navigation options."""
        self.state.increment_attempts()
        current_step_desc = self.step_descriptions.get(self.state.step, f"step {self.state.step}")

        if self.state.invalid_attempts == 1:
            message = f"Invalid input for {current_step_desc}."
            if context_message:
                message += f" {context_message}"
            return f"{message}\n\nOptions:\nTry again\n Type 'previous' to go back\n Type 'restart' to start over"

        elif self.state.invalid_attempts == 2:
            message = f"Invalid input again for {current_step_desc}."
            if context_message:
                message += f" {context_message}"
            return f"{message}\n\nPlease choose:\n Provide correct input\n 'previous' - go to previous step\n'restart' - start completely over\n"

        elif self.state.has_exceeded_max_attempts():
            return self.get_max_attempts_options()

        return "Please provide valid input or use navigation commands (previous/restart)."

    def get_max_attempts_options(self) -> str:
        """Get options when max attempts exceeded."""
        current_step = self.state.step
        message = "Too many invalid attempts.\n\nYour options:\n"

        if current_step > 0:
            message += f"'previous' - go back to {self.step_descriptions.get(current_step-1, 'previous step')}\n"
        if current_step > 1:
            message += f"'back2' - go back to {self.step_descriptions.get(current_step-2, 'two steps back')}\n"

        message += "'restart' - start completely over\n"
        #message += "Or provide the correct input to continue"

        return message

    def process_navigation_command(self, message: str) -> tuple:
        """Process navigation commands. Returns (is_navigation_command, response)"""
        message_lower = message.strip().lower()

        if message_lower in ['help', '?']:
            return True, self.get_help_for_current_step()

        elif message_lower in ['restart', 'start over', 'reset']:
            self.chatbot.reset_conversation()
            return True, "Restarted completely. Please describe what you need a Rego policy for:"

        elif message_lower in ['previous', 'back', 'prev']:
            return True, self.go_back_one_step()

        elif message_lower == 'back2':
            return True, self.go_back_two_steps()

        return False, ""

    def go_back_one_step(self) -> str:
        """Go back one step."""
        current_step = self.state.step
        if current_step <= 0:
            return "Already at the beginning. Cannot go back further."

        target_step = current_step - 1
        return self.navigate_to_step(target_step)

    def go_back_two_steps(self) -> str:
        """Go back two steps."""
        current_step = self.state.step
        if current_step <= 1:
            return "Cannot go back two steps from here."

        target_step = max(0, current_step - 2)
        return self.navigate_to_step(target_step)

    def navigate_to_step(self, target_step: int) -> str:
        """Navigate to specific step."""
        self.state.reset_to_step(target_step)
        return self.get_prompt_for_step(target_step)

    def get_prompt_for_step(self, step: int) -> str:
        """Get appropriate prompt for a step."""
        prompts = {
            0: "Back to the beginning. Please describe what you need a Rego policy for:",
            1: f"Back to use case selection.\nAvailable use cases:\n{self.chatbot.format_options_list(self.state.usecase) if self.state.usecase else 'Please start with your query first.'}\nSelect a use case:",
            2: f"Back to vendor selection.\nAvailable vendors:\n{self.chatbot.format_options_list(self.state.vendors) if len(self.state.vendors) else 'No vendors available.'}\nSelect a vendor:",
            3: f"Back to parameter search. Please enter {self.state.total_params_needed} parameter names separated by commas:",
            4: "Back to parameter confirmation. Let me show you the current parameter options again...",
            5: "Back to parameter list confirmation. Please review the parameter list again.",
            6: "Back to operator selection. Please select an operator for the current parameter.",
            7: "Back to parameter value input. Please provide values for the parameters."
        }

        return prompts.get(step, f"Returned to step {step}. Please continue from here.")

    def get_help_for_current_step(self) -> str:
        """Get help for the current step."""
        step = self.state.step

        help_messages = {
            0: "Enter a description of what you need a Rego policy for.\nExample: 'I need a rego policy for kubernetes resource limits'",
            1: f"Select a use case by entering its number (1 to {len(self.state.usecase) if self.state.usecase else 'N'}).",
            2: f"Select a vendor by entering its number (1 to {len(self.state.vendors) if self.state.vendors else 'N'}) or type the vendor name.",
            3: f"Enter {self.state.total_params_needed} parameter names separated by commas.\nExample: 'mcc, retrytimer'",
            4: "Respond with 'Yes'/'No' to confirm parameters, or select from numbered options.",
            5: "Respond with 'Yes' to proceed with the parameter list, or 'No' to modify it.",
            6: f"Select an operator by entering its number (1 to {len(self.state.allowed_ops)}).",
            7: "Provide a value for the current parameter, or type 'skip' to leave it empty.",
            8: "Type 'Yes' to validate and save the policy, or 'No' to start over."
        }

        help_text = help_messages.get(step, "No specific help available.")
        help_text += "\n\nNavigation: 'previous', 'restart', or 'help'"
        return help_text

class MultiParameterChatbot:
    """Enhanced chatbot for multiple parameter selection with improved error handling."""

    def __init__(self, faiss_obj, rt_module, dp_module, gen_rego_module=None):
        self.faiss_obj = faiss_obj
        self.rt = rt_module
        self.dp = dp_module
        self.gen_rego = gen_rego_module
        self.state = ChatbotState()
        self.nav_handler = NavigationHandler(self)
        # Uncomment when you have the evaluator
        self.evaluator = DeepEvalRegoEvaluator(
            generator=self.gen_rego,
            state=self.state,
            use_local_model=True  # Use your Mistral model for evaluation
            )

    # Function to search parameters (dummy placeholder for actual function)
    def search_parameters(self, excel_data, vendor, partial_param):
        # Filter the dataframe based on the vendor
        if vendor != "Generic":
            filtered_df = excel_data[excel_data['Vendor'] == vendor]
        else:
            filtered_df = excel_data

        # Find rows where ParameterShortName contains the partial_param
        matching_df = filtered_df[filtered_df['ParameterShortName'].str.contains(partial_param, case=False, na=False)]

        # Return a list of dictionaries with both ParameterShortName and Range
        return matching_df[['ParameterShortName', 'Range']].to_dict(orient='records')



    def handle_invalid_input(self, context_message: str = "") -> str:
        """Enhanced invalid input handler with navigation options."""
        return self.nav_handler.handle_invalid_input_with_navigation(context_message)

    def reset_conversation(self):
        """Reset conversation to beginning."""
        self.state = ChatbotState()
        self.nav_handler = NavigationHandler(self)
        self.evaluator = DeepEvalRegoEvaluator(
            generator=self.gen_rego,
            state=self.state,
            use_local_model=True  # Use your Mistral model for evaluation
            )

    def validate_number_selection(self, message: str, max_value: int) -> Tuple[bool, Optional[int]]:
        """Validate number selection input."""
        try:
            selected_number = int(message.strip())
            if 1 <= selected_number <= max_value:
                return True, selected_number
            return False, None
        except ValueError:
            return False, None

    def format_options_list(self, items: List[str], start_index: int = 1) -> str:
        """Format a list of items with numbered options."""
        return "\n".join([f"{i + start_index}. {item}" for i, item in enumerate(items)])

    def process_usecase_selection(self, message: str) -> str:
        """Process initial usecase retrieval."""
        try:
            print(f"Processing message: {message}")
            usecase = self.rt.retrieve_usecase(message)
            if not usecase:
                return self.handle_invalid_input("No usecases found for your query. Please try describing your needs differently.")

            self.state.usecase = usecase
            self.state.usecases = self.format_options_list(usecase)
            self.state.step = 1
            self.state.reset_attempts()
            return (f"We've following use cases, please specify the use case for which rego policy has to be generated?\n"
                   f"{self.state.usecases}")
        except Exception as e:
            print(f"Error in process_usecase_selection: {e}")
            return "An error occurred while retrieving usecases. Please try again."

    def process_usecase_number_selection(self, message: str) -> str:
        """Process usecase number selection."""
        is_valid, selected_number = self.validate_number_selection(message, len(self.state.usecase))

        if not is_valid:
            context = f"Please enter a number between 1 and {len(self.state.usecase)}."
            return self.handle_invalid_input(context)

        try:
            vendors = []
            selected_usecase = self.state.usecase[selected_number - 1]
            self.state.selected_usecase = selected_usecase
            self.state.step = 2
            vendors = self.dp.get_all_vendors(self.faiss_obj.excel_data)
            vendors = np.insert(vendors, 0, "Generic")
            self.state.vendors = vendors
            if vendors.size == 0:
                return "No vendors available from dataset."
            options = self.format_options_list(vendors)
            return f"Please let me know if you want the parameter for any specific vendors:\n{options}"

        except Exception as e:
            print(f"Error in process_usecase_number_selection: {e}")
            return "An error occurred while processing your selection. Please try again."

    def process_vendor_selection(self, message: str) -> str:
        """Process vendor selection."""
        # Handle direct vendor name input
        vendor_name = message.strip()
        if vendor_name.lower() in [v.lower() for v in self.state.vendors]:
            vendor = next(v for v in self.state.vendors if v.lower() == vendor_name.lower())
            self.state.vendor = vendor
            self.state.step = 3
            self.state.reset_attempts()
            return (f"Please type the parameter names separated by commas (e.g., mcc, retrytimer, endcAllowed). "
                       f"I'll search for all parameters.")

        # Handle numbered selection
        is_valid, selected_number = self.validate_number_selection(message, len(self.state.vendors))

        if is_valid:
            try:
                vendor = self.state.vendors[selected_number - 1]
                self.state.vendor = vendor
                self.state.step = 3
                self.state.reset_attempts()
                return (f"Please type the parameter names separated by commas (e.g., mcc, retrytimer, endcAllowed). "
                       f"I'll search for all parameters.")
            except IndexError:
                pass

        context = f"Please enter a number between 1 and {len(self.state.vendors)} or type the exact vendor name."
        return self.handle_invalid_input(context)

    def process_multiple_parameter_search(self, message: str) -> str:
        """Process search for multiple parameters."""
        try:
            search_terms = [term.strip() for term in message.split(',') if term.strip()]
            expected_count = len(search_terms)
            self.state.total_params_needed = expected_count

            self.state.current_search_terms = search_terms
            self.state.current_matches = {}

            # Search for each parameter
            all_results = []
            if self.state.vendor != "Generic":
                df = self.faiss_obj.excel_data
            else:
                df = self.faiss_obj.aai_data
            for term in search_terms:
                matches = self.search_parameters(df, self.state.vendor, term)
                if matches and self.state.vendor != "Generic":
                    print("Entering not generic")
                    for match in matches:
                        range_val = match['Range']
                        mo_types = df[
                            (df['Vendor'] == self.state.vendor) &
                            (df['ParameterShortName'] == match['ParameterShortName'])
                        ]['ManagedObject'].unique() if hasattr(self.faiss_obj, 'excel_data') else ['DefaultMO']
                        for mo_type in mo_types:
                            self.state.current_matches[f"{match['ParameterShortName']}({mo_type})"] = {
                                'param': match['ParameterShortName'],
                                'mo_type': mo_type,
                                'search_term': term,
                                'range': range_val
                            }
                            all_results.append(f"{match['ParameterShortName']}({mo_type}) - matching '{term}'")
                elif matches and self.state.vendor == "Generic":
                    print("Entering Generic")
                    for match in matches:
                        mo_types = df[
                            (df['ParameterShortName'] == match['ParameterShortName'])
                        ]['ManagedObject'].unique() if hasattr(self.faiss_obj, 'excel_data') else ['DefaultMO']
                        for mo_type in mo_types:
                            self.state.current_matches[f"{match['ParameterShortName']}({mo_type})"] = {
                                'param': match['ParameterShortName'],
                                'mo_type': mo_type,
                                'search_term': term,
                            }
                            all_results.append(f"{match['ParameterShortName']}({mo_type}) - matching '{term}'")

            if not all_results:
                return (f"No matching parameters found for any of the search terms.\n"
                        f"Please try different parameter names.\n{self.handle_invalid_input()}")

            # Start confirming parameters one by one
            self.state.current_param_index = 0
            self.state.step = 4
            return self.get_next_parameter_confirmation()

        except Exception as e:
            print(f"Error in process_multiple_parameter_search: {e}")
            return "Error during parameter search. Please try again."

    def get_next_parameter_confirmation(self) -> str:
        """Get confirmation for the next parameter."""
        search_terms = self.state.current_search_terms

        if self.state.current_param_index >= len(search_terms):
            return self.show_parameter_summary()

        current_term = search_terms[self.state.current_param_index]

        # Find matches for current search term
        matches_for_term = []
        for key, value in self.state.current_matches.items():
            if value['search_term'] == current_term:
                matches_for_term.append(key)

        if not matches_for_term:
            self.state.current_param_index += 1
            response = f"No matches found for '{current_term}'. Skipping to next parameter.\n\n"
            next_response = self.get_next_parameter_confirmation()
            return response + next_response

        self.state.pending_matches = matches_for_term

        if len(matches_for_term) == 1:
            match_key = matches_for_term[0]
            match_info = self.state.current_matches[match_key]
            return (f"I found {match_info['param']} ({match_info['mo_type']}) matching '{current_term}'. "
                f"Do you want to select this parameter? (Yes/No):")
        else:
            options = "\n".join([f"{idx+1}. {match}" for idx, match in enumerate(matches_for_term)])
            return (f"I found multiple parameters matching '{current_term}':\n{options}\n"
                   f"Please select the one you want (enter the number), or type 'none' to skip:")

    def process_parameter_confirmation(self, message: str) -> str:
        """Process user's confirmation (Yes/No or numbered selection)."""
        try:
            message_lower = message.strip().lower()

            # Single match case expecting Yes/No
            if len(self.state.pending_matches) == 1:
                if message_lower == 'yes':
                    selected_key = self.state.pending_matches[0]
                    selected_info = self.state.current_matches[selected_key]
                    self.state.confirmed_params.append(selected_info)
                    response = f"Added {selected_info['param']} ({selected_info['mo_type']}) to selection.\n\n"
                    self.state.reset_attempts()
                elif message_lower == 'no':
                    response = f"Skipped parameter for search term '{self.state.current_search_terms[self.state.current_param_index]}'.\n\n"
                    self.state.reset_attempts()
                else:
                    return self.handle_invalid_input("Please respond with 'Yes' to confirm or 'No' to skip this parameter.")

                self.state.current_param_index += 1
                self.state.pending_matches = []
                return response + self.get_next_parameter_confirmation()

            # Multiple match case expecting number or 'none'
            else:
                if message_lower == 'none':
                    response = f"Skipped parameter for search term '{self.state.current_search_terms[self.state.current_param_index]}'.\n\n"
                    self.state.current_param_index += 1
                    self.state.pending_matches = []
                    self.state.reset_attempts()
                    return response + self.get_next_parameter_confirmation()

                try:
                    selection = int(message.strip())
                    if 1 <= selection <= len(self.state.pending_matches):
                        selected_key = self.state.pending_matches[selection - 1]
                        selected_info = self.state.current_matches[selected_key]
                        self.state.confirmed_params.append(selected_info)
                        response = f"Selected {selected_info['param']} ({selected_info['mo_type']}).\n\n"
                        self.state.current_param_index += 1
                        self.state.pending_matches = []
                        self.state.reset_attempts()
                        return response + self.get_next_parameter_confirmation()
                    else:
                        context = f"Please enter a number between 1 and {len(self.state.pending_matches)}, or type 'none' to skip."
                        return self.handle_invalid_input(context)
                except ValueError:
                    context = f"Please enter a number between 1 and {len(self.state.pending_matches)}, or type 'none' to skip."
                    return self.handle_invalid_input(context)

        except Exception as e:
            print(f"Error in process_parameter_confirmation: {e}")
            return self.handle_invalid_input()

    def show_parameter_summary(self) -> str:
        """Show summary of selected parameters."""
        if not self.state.confirmed_params:
            return self.handle_invalid_input("No parameters were selected. Please try the parameter search again.")
        param_list = "\n".join([f"  {p['param']} ({p['mo_type']})" for p in self.state.confirmed_params])
        self.state.step = 5
        self.state.reset_attempts()
        return (f"Following are the list of parameters to be used:\n{param_list}\n\n"
                f"Please check if this list is fine (Yes/No):")

    def process_parameter_list_confirmation(self, message: str) -> str:
        """Process confirmation of the parameter list."""
        message_lower = message.strip().lower()

        if message_lower == 'yes':
            response_template = self.rt.get_response_template(self.state.selected_usecase, len(self.state.confirmed_params), self.state.vendor)
            self.state.response_template = response_template
            self.state.current_param_index = 0
            for param_info in self.state.confirmed_params:
                self.state.add_parameter(
                    param_name=param_info['param'],
                    mo_type=param_info['mo_type']
                )
            if self.state.vendor != "Generic":
                self.state.step = 7 # Skip operator and value selection, go directly to value input
                return self.generate_multi_parameter_policy() # Call policy generation directly
            else:
                self.state.step = 8
                return self.generate_aai_policy()

        elif message_lower == 'no':
            self.state.step = 3
            self.state.confirmed_params = []
            self.state.current_matches = {}
            self.state.current_param_index = 0
            return ("Let's select parameters again. Please type the parameter names "
                   "separated by commas (e.g., mcc, retrytimer):")

        return self.handle_invalid_input("Please respond with 'Yes' to confirm or 'No' to select parameters again.")

    def request_next_operator(self) -> str:
        """Request operator for the next parameter."""
        if self.state.current_param_index >= len(self.state.parameters):
            return self.request_parameter_values()

        param = self.state.parameters[self.state.current_param_index]
        operators = self.format_options_list(self.state.allowed_ops)

        return (f"Please enter the operator you want to apply for {param.param_name} "
               f"in {param.mo_type} MOType:\n{operators}")

    def process_operator_selection(self, message: str) -> str:
        """Process operator selection for current parameter."""
        is_valid, selected_number = self.validate_number_selection(message, len(self.state.allowed_ops))

        if not is_valid:
            context = f"Please enter a number between 1 and {len(self.state.allowed_ops)}."
            return self.handle_invalid_input(context)

        try:
            operator = self.state.allowed_ops[selected_number - 1]
            param = self.state.parameters[self.state.current_param_index]
            param.operator = operator
            self.state.current_param_index += 1
            if self.state.current_param_index < len(self.state.parameters):
                return self.request_next_operator()
            else:
                self.state.current_param_index = 0
                self.state.step = 7
                return self.request_parameter_values()
        except Exception as e:
            print(f"Error processing operator selection: {e}")
            return self.handle_invalid_input()

    def request_parameter_values(self) -> str:
        """Request values for parameters, one by one."""
        if self.state.current_param_index < len(self.state.parameters):
            current_param = self.state.parameters[self.state.current_param_index]
            key = f"{current_param.param_name}({current_param.mo_type})"
            range_val = self.state.current_matches.get(key, {}).get('range', 'unspecified')
            return (f"Please provide a value for parameter '{current_param.param_name}' "
                  f"(Managed Object: {current_param.mo_type}, Range: {range_val})")
        else:
            return self.generate_multi_parameter_policy()

    def process_parameter_values(self, message: str) -> str:
        """Process parameter values input one by one."""
        try:
            param_index = self.state.current_param_index

            if param_index >= len(self.state.parameters):
                return self.generate_multi_parameter_policy()

            current_param = self.state.parameters[param_index]
            key = f"{current_param.param_name}({current_param.mo_type})"
            allowed_range = self.state.current_matches.get(key, {}).get('range', None)
            # Validate the input against the range
            is_valid, validation_message = self.validate_input(message.strip(), allowed_range)

            if not is_valid:
                self.state.increment_attempts()
                if self.state.has_exceeded_max_attempts():
                    self.reset_conversation()
                    return ("Too many invalid attempts. Let's start over.\n"
                            "Please describe what you're looking for:")
                return f"Invalid value: {validation_message} Please try again."

            if message.strip().lower() == "skip":
                pass
            else:
                self.state.parameters[param_index].value = message.strip()

            if self.state.current_param_index < len(self.state.parameters)-1:
                self.state.current_param_index += 1
                return self.request_parameter_values()
            else:
                self.state.current_param_index = 0
                self.state.step = 7
                return self.generate_multi_parameter_policy()

        except Exception as e:
            print(f"Error processing parameter values: {e}")
            return "Error processing values. Please try again."

    def calculate_average(self, metrics):
        top_k_values = [v['top_k'] for v in metrics.values()]
        mrr_values = [v['mrr'] for v in metrics.values()]

        top_k_avg = sum(top_k_values) / len(top_k_values)
        mrr_avg = sum(mrr_values) / len(mrr_values)

        print(f"Average top_k: {top_k_avg}")
        print(f"Average mrr: {mrr_avg}")

        return top_k_avg, mrr_avg

    def generate_multi_parameter_policy(self) -> str:
        """Generate Rego policy with reference-based evaluation."""
        try:
            contexts = []
            context_dict = {}
            ret_metrics = {}

            for param in self.state.parameters:
                # Create query for retrieval
                query = (f"Vendor is {self.state.vendor} has attribute {param.param_name} "
                        f"in MO Type {param.mo_type}")

                # Retrieve relevant rows/documents
                retrieved_rows = self.rt.retrieve_row(query, self.state.vendor, self.faiss_obj.excel_data, top_k=5)
                param.rows = retrieved_rows

                # Create contexts from all retrieved data
                retrieved_contexts = []
                best_contexts = []
                context_list = []
                for _, row in retrieved_rows.iterrows():
                    context = self.rt.create_context(row, param.operator, param.value, len(self.state.parameters))
                    context_text = self.context_to_text(context)
                    retrieved_contexts.append(context_text)
                    best_contexts.append(context)
                print("Retrieved_contexts are:", retrieved_contexts)

                # Evaluate retrieval (uncomment when evaluator is available)
                '''
                eval_results = self.evaluator.evaluate_retrieval(
                     query,
                     retrieved_contexts,
                     k_values=[1, 3, 5],
                     threshold=0.8
                 )
                 '''
                # print("Best contexts are", best_contexts)

                # Store results
                context_dict[param.param_name] = best_contexts[0]
                '''
                ret_metrics[param.param_name] = {
                     'top_1_accuracy': eval_results.get('Top_1_Accuracy', 0.0),
                     'top_3_accuracy': eval_results.get('Top_3_Accuracy', 0.0),
                     'mrr': eval_results.get('MRR', 0.0)
                }
                '''
                contexts.append(best_contexts[0])

            # Continue with policy generation...
            combined_context = self.combine_context_updated(contexts)
            print("Combined_context is ", combined_context)
            context_list = contexts

            prompt = self.gen_rego.generate_rego_prompt(combined_context, self.state.response_template)
            generated_policy = self.gen_rego.generate_rego(prompt)

            gen_metrics_results, faith_per_param, rel_per_param = self.evaluator.evaluate_generation(generated_policy, context_list)

            # Calculate comprehensive averages (uncomment when metrics are available)
            avg_metrics = self.calculate_comprehensive_averages(ret_metrics)

            # Print comprehensive results (uncomment when metrics are available)
            #self.print_comprehensive_metrics(ret_metrics, avg_metrics)
            self.print_generative_metrics(gen_metrics_results, faith_per_param, rel_per_param)

            self.state.generated_policy = generated_policy
            # self.state.retrieval_metrics = ret_metrics
            self.state.step = 8

            return (f"Please find the rego policy here:\n\n{generated_policy}\n\n"
                    f"Please enter 'Yes' to save the rego code & validate with opa binary")

        except Exception as e:
            print(f"Error in generate_multi_parameter_policy_with_reference: {str(e)}")
            return f"Error generating policy: {str(e)}"

    def generate_aai_policy(self) -> str:
        """Generate Rego policy with reference-based evaluation."""
        try:
            contexts = []
            context_dict = {}
            ret_metrics = {}
            eval_query_list = ''

            for param in self.state.parameters:
                # Create query for retrieval
                query = (f"attribute {param.param_name} : MO Type {param.mo_type}")
                eval_query = (f'\"{param.mo_type}\",\"{param.param_name}\"')
                eval_query_list = eval_query + eval_query_list
                # Retrieve relevant rows/documents
                retrieved_rows = self.rt.retrieve_row(query, self.state.vendor, self.faiss_obj.aai_data, top_k=5)
                param.rows = retrieved_rows

                # Create contexts from all retrieved data
                retrieved_contexts = []
                best_contexts = []
                context_list = []
                for _, row in retrieved_rows.iterrows():
                    context = self.rt.create_context_aai(row)
                    context_text = self.context_to_text(context)
                    retrieved_contexts.append(context_text)
                    best_contexts.append(context)
                print("Retrieved_contexts are:", retrieved_contexts)

                # Evaluate retrieval (uncomment when evaluator is available)
                #eval_results = self.evaluator.evaluate_retrieval(
                #     query,
                #     retrieved_contexts,
                #     k_values=[1, 3, 5],
                #     threshold=0.8
                #)

                #context_dict[param.param_name] = best_contexts[0]

                #ret_metrics[param.param_name] = {
                #     'top_1_accuracy': eval_results.get('Top_1_Accuracy', 0.0),
                #     'top_3_accuracy': eval_results.get('Top_3_Accuracy', 0.0),
                 #    'mrr': eval_results.get('MRR', 0.0)
                #}

                contexts.append(best_contexts[0])

            # Continue with policy generation...
            combined_context = self.combine_context_aai(contexts)
            print("Combined_context is ", combined_context)
            context_list = contexts
            print("Context_list", context_list)
            prompt = self.gen_rego.generate_generic_rego_prompt(combined_context, self.state.response_template)
            generated_policy = self.gen_rego.generate_rego(prompt)
            combined = ''

            # Define custom criteria for Rego-specific evaluation
            custom_criteria = {
                "Generated output should be a proper rego code which should contain all the attributes and motype from the context somewhere in the generated policy."}
            #}
            print("eval_query", eval_query_list)
            eval_query_list = "All the attributes should be present somewhere in the actual output:" + eval_query_list

            print("eval_query_list", eval_query_list)
                

            # Single evaluation
            #result = self.evaluator.evaluate_single(
            #query="Create policy for Nokia parameter earfcnDL equals 1234",
            #generated_policy="package nokia\n\nallow if {\n    input.vendor == \"Nokia\"\n    input.earfcnDL == 1234\n}",
            #context=[{
            #    "Attribute": "earfcnDL",
            #    "MOType": "EUtranCellFDD",
            #    "Value": "1234",
            #    "Operation": "equals"
            #}],
            #expected_output=None,
            #custom_criteria=custom_criteria
            #)

            # Single evaluation
            result = self.evaluator.evaluate_single(
            query=eval_query_list,
            generated_policy=generated_policy,
            context=context_list,
            expected_output="Expected output should be a rego code with attribute and motype in meaningful way",
            custom_criteria=custom_criteria
            )

            self.evaluator.print_evaluation_report(result)
            # Batch evaluation
            ##test_cases = [
            ##    {
            ##    "query": "Create Nokia policy for earfcnDL equals 1234",
            ##    "context": [{
            ##    "Attribute": "earfcnDL",
            ##    "MOType": "EUtranCellFDD",
            ##    "Value": "1234",
            ##    "Operation": "equals"
            ##    }],
            ##    "response_template": "...",
            ##    "vendor": "Nokia"
            ##    },
            # Add more test cases...
            ##]
            ##batch_results = self.evaluator.evaluate_batch(test_cases, custom_criteria)
            ##self.evaluator.print_batch_summary(batch_results)

            # Save results
            #with open('deepeval_results.json', 'w') as f:
            #    json.dump(batch_results, f, indent=2)

            #gen_metrics_results, faith_per_param, rel_per_param = self.evaluator.evaluate_generation(generated_policy, context_list)

            # Calculate comprehensive averages (uncomment when metrics are available)
            #avg_metrics = self.calculate_comprehensive_averages(ret_metrics)

            # Print comprehensive results (uncomment when metrics are available)
            #self.print_comprehensive_metrics(ret_metrics, avg_metrics)
            #self.print_generative_metrics(gen_metrics_results, faith_per_param, rel_per_param)

            self.state.generated_policy = generated_policy
            # self.state.retrieval_metrics = ret_metrics
            self.state.step = 8

            return (f"Please find the rego policy here:\n\n{generated_policy}\n\n"
                    f"Please enter 'Yes' to save the rego code & validate with opa binary")

        except Exception as e:
            print(f"Error in generate_aai_policy_with_reference: {str(e)}")
            return f"Error generating policy: {str(e)}"

    def calculate_comprehensive_averages(self, ret_metrics: dict) -> dict:
        """Calculate comprehensive average metrics."""
        if not ret_metrics:
            return {}

        totals = {}
        count = len(ret_metrics)

        # Initialize totals
        for param_name, metrics in ret_metrics.items():
            for metric_name, value in metrics.items():
                if metric_name not in totals:
                    totals[metric_name] = 0.0
                totals[metric_name] += value

        # Calculate averages
        averages = {}
        for metric_name, total in totals.items():
            averages[metric_name.replace('_', '_')] = total / count

        return averages

    def print_comprehensive_metrics(self, ret_metrics: dict, avg_metrics: dict):
        """Print comprehensive metrics in a nice format."""
        print("\n" + "="*60)
        print("COMPREHENSIVE RAG RETRIEVAL METRICS")
        print("="*60)

        print("\nAVERAGE METRICS ACROSS ALL PARAMETERS:")
        print("-" * 40)
        for metric_name, value in avg_metrics.items():
            print(f"{metric_name.replace('_', ' ').title()}: {value:.4f}")

        print("\nPER-PARAMETER DETAILED METRICS:")
        print("-" * 40)
        for param_name, metrics in ret_metrics.items():
            print(f"\n{param_name}:")
            for metric_name, value in metrics.items():
                print(f"{metric_name.replace('_', ' ').title()}: {value:.4f}")

    def print_generative_metrics(self, avg_metrics, per_param_faith, per_param_rel):
        """Print comprehensive metrics in a nice format."""
        print("\n" + "="*60)
        print("COMPREHENSIVE RAG GENERATIVE METRICS")
        print("="*60)

        print("\nAVERAGE METRICS ACROSS ALL PARAMETERS:")
        print("-" * 40)
        for metric_name, value in avg_metrics.items():
            print(f"{metric_name.replace('_', ' ').title()}: {value:.4f}")
        print("\nPER-PARAMETER DETAILED METRICS:")
        print("-" * 40)

        # Print formatted output
        # Extract parameter name (excluding 'vendor')
        param_list = [key for key in per_param_faith.keys() if key != 'vendor']
        for param_name in param_list:
            print(f"WEIGHTS OF ALL THE FIELDS OF PARAMETER FOR CALCULATING FAITHFULNESS: {param_name}")
            print("-----------------------------------------------------------------------------------")
            if self.state.vendor != "Generic":
                print(f"Vendor: {per_param_faith['vendor']}")
            print(f"{param_name}: ")
            print("-----------------------------------------------------------------------------------")
            for key, value in per_param_faith[param_name].items():
                print(f"'{key}': {value},")

        # Extract parameter name (excluding 'vendor')
        param_list = [key for key in per_param_rel.keys() if key != 'vendor']
        for param_name in param_list:
            print(f"\nWEIGHTS OF ALL THE FIELDS OF PARAMETER FOR CALCULATING RELEVANCY:  {param_name}")
            print("------------------------------------------------------------------------------------")
            if self.state.vendor != "Generic":
                print(f"Vendor: {per_param_rel['vendor']}")
            print(f"{param_name}: ")
            print("-----------------------------------------------------------------------------------")
            for metric_name, value in per_param_rel[param_name].items():
                print(f"'{metric_name }' : {value},")

    def context_to_text(self, context: dict) -> str:
        if len(self.state.parameters)==1 and self.state.vendor != "Generic":
            return f"Vendor is {context['Vendor']} has attribute {context['Attribute'].split('.')[-1]} in MO Type {context['MOType']}"
        elif len(self.state.parameters)!=1 and self.state.vendor != "Generic":
            return f"Vendor is {context['Vendor']} has attribute {context['Attribute'].split('.')[-1]}"
        return f"attribute {context['Attribute'].split('.')[-1]} in Mo Type {context['MOType']}"

    def combine_contexts(self, contexts: List[str]) -> str:
        """Combine multiple parameter contexts into a single context."""
        if len(contexts) == 1:
            return contexts[0]
        print("Contexts:::::::::", contexts)

        combined = "Multi-parameter combination:\n"
        for i, context in enumerate(contexts, 1):
            combined += f"Parameter {i}: {context}\n"
        print("combined context", combined)
        return combined

    def format_value(self, value_str):
        try:
            parsed = ast.literal_eval(value_str)
            if isinstance(parsed, int):
                return parsed
            elif isinstance(parsed, list):
                formatted_items = []
                for item in parsed:
                    if isinstance(item, str):
                        formatted_items.append(f'"{item}"')
                    else:
                        formatted_items.append(str(item))
                return f"[{', '.join(formatted_items)}]"
            else:
                return f'"{parsed}"'
        except (ValueError, SyntaxError):
            return f'"{value_str}"'

    def combine_context(self, contexts: List[str]) -> str:
        new_dict = {}
        for i, item in enumerate(contexts, start=1):
            for key, value in item.items():
                key_lower = key.lower()
                if key_lower == 'attribute':
                    new_dict[f'attribute{i}'] = value
                elif key_lower == 'value':
                    new_dict[f'value{i}'] = self.format_value(value)
                elif key_lower == 'operation':
                    new_dict[f'operator{i}'] = value
                else:
                    # Add other keys like Vendor, MOType, etc.
                    new_dict[f'{key_lower}{i}'] = value
        print(new_dict)
        return new_dict

    def combine_context_aai(self, contexts: List[str]) -> str:
        combined = "Multi-parameter combination:\n"
        for i, context in enumerate(contexts, 1):
            combined += f"Parameter {i}: {context}\n"
        return combined

    def combine_context_updated(self, contexts: List[str]) -> str:
        combined = "Multi-parameter combination:\n"
        for i, context in enumerate(contexts, 1):
            value = context["Value"]

            # Auto-detect and convert value types
            if isinstance(value, str):
                lower_val = value.lower()

                # Handle boolean
                if lower_val == "true":
                    value = "true"
                elif lower_val == "false":
                    value = "false"

                # Handle numbers
                elif value.replace('.', '', 1).isdigit():
                    value = float(value) if '.' in value else int(value)

                # Handle list-like strings
                elif value.startswith("[") and value.endswith("]"):
                    items = [v.strip() for v in value[1:-1].split(",")]
                    # Infer if elements are booleans or numbers
                    processed_items = []
                    for item in items:
                        item_lower = item.lower()
                        if item_lower == "true":
                            processed_items.append("true")
                        elif item_lower == "false":
                            processed_items.append("false")
                        elif item.replace('.', '', 1).isdigit():
                            processed_items.append(float(item) if '.' in item else int(item))
                        else:
                            processed_items.append(item)
                    value = processed_items

                # Update the context
                context["Value"] = value

            combined += f"Parameter {i}: {context}\n"

        return combined

    def opa_validation(self, message: str) -> str:
        """OPA validates the rego code generated."""
        message_lower = message.strip().lower()
        if message_lower == 'yes':
            lines = self.state.generated_policy.split("\n")
            # Find the start index of the policy
            start_index = next((i for i, line in enumerate(lines) if line.strip().startswith("package")), None)
            print("start_index", start_index)
            # Find the end index where the line consists only of asterisks
            end_index = next((i for i, line in enumerate(lines[start_index + 1:], start_index + 1)
                  if set(line.strip().replace(' ', '')) == {'*'}), len(lines))
            print("end_index", end_index)
            # Extract the Rego policy excluding the asterisk line
            rego_policy = "\n".join(lines[start_index:end_index]) if start_index is not None else ""

            # Extract package name for filename
            package_match = re.search(r'package\s+([^\s]+)', lines[start_index]) if start_index is not None else None
            filename = f"{package_match.group(1).replace('.', '_')}.rego" if package_match else "default_policy.rego"

            print("filename", filename)
            # Write the Rego policy to the file
            with open(filename, "w") as file:
                file.write(rego_policy)

            print(f" Rego policy has been written to '{filename}' without the asterisk line.")

            result = subprocess.run(["./opa", "check", filename], capture_output=True, text=True)
            self.reset_conversation()
            if result.returncode == 0:
                return ("Rego policy generated is valid.\nHope you're happy with generated rego.\nPlease start over for another policy generation")
            else:
                print("Error from OPA binary is:", result.stderr)
                return f"Validation failed:\n '{result.stderr}'\n. Please start over for another policy generation."
        else:
            return "Please start over for another policy generation"

    def validate_input(self, value, allowed_range):
        """
        Validates the user input against an allowed range dynamically.
        Returns a tuple (is_valid, suggestion).
        """
        if pd.isna(allowed_range) or allowed_range == 'unspecified':
            return (True, None) # No validation rule defined, assume valid

        if not isinstance(allowed_range, str):
            allowed_range = str(allowed_range)

        allowed_range = allowed_range.strip()

        # Case 1: "X chars" or "min..max chars" for string length validation
        if "chars" in allowed_range:
            try:
                # Handle "min..max chars"
                if ".." in allowed_range:
                    parts = allowed_range.split("..", 1)
                    min_len = int(parts[0])
                    max_len = int(parts[1].split()[0])
                    if min_len <= len(str(value)) <= max_len:
                        return (True, None)
                    else:
                        return (False, f"The value must be between {min_len} and {max_len} characters long.")
                # Handle "X chars"
                else:
                    length = int(allowed_range.split()[0])
                    if len(str(value)) == length:
                        return (True, None)
                    else:
                        return (False, f"The value must have {length} characters.")
            except (ValueError, IndexError):
                return (False, "Invalid range format for character length.")

        # Case 2: "min..max" for numerical range validation
        elif ".." in allowed_range:
            try:
                parts = allowed_range.split("..", 1)
                min_val = int(parts[0])
                max_val_part = parts[1].split(" ")[0]
                max_val = int(max_val_part)
                # Try converting value to float first for wider compatibility
                try:
                    value_num = float(value)
                except ValueError:
                    return (False, "Value is not a valid number for this range.")

                if min_val <= value_num <= max_val:
                    return (True, None)
                else:
                    return (False, f"Please enter a value between {min_val} and {max_val}.")
            except (ValueError, TypeError, IndexError):
                return (False, "Invalid range format for numerical range.")

        # Case 3: Specific allowed values (e.g., "active, inactive", "true, false")
        else:
            allowed_values = [v.strip().lower() for v in allowed_range.split(',')]
            if str(value).strip().lower() in allowed_values:
                return (True, None)
            else:
                return (False, f"Allowed values are: {', '.join(allowed_values)}.")

        return (False, "Unknown range format.")

    def chatbot_func(self, message: str, history: List = None) -> str:
        """Main chatbot function with multi-parameter support and enhanced navigation."""
        if history is None:
            history = []

        message = message.strip()

        # Handle empty messages
        if not message:
            return "Please provide a valid input."

        # Check for navigation commands first
        is_nav_command, nav_response = self.nav_handler.process_navigation_command(message)
        if is_nav_command:
            return nav_response

        # Check if message contains 'rego' for initial filtering
        if self.state.step == 0 and 'rego' not in message.lower():
            return self.handle_invalid_input("I can only assist with Rego-related queries. Please mention 'rego' to begin.")

        try:
            if self.state.step == 0:
                return self.process_usecase_selection(message)

            elif self.state.step == 1:
                return self.process_usecase_number_selection(message)

            elif self.state.step == 2:
                return self.process_vendor_selection(message)

            elif self.state.step == 3:
                return self.process_multiple_parameter_search(message)

            elif self.state.step == 4:
                return self.process_parameter_confirmation(message)

            elif self.state.step == 5:
                return self.process_parameter_list_confirmation(message)

            elif self.state.step == 6:
                return self.process_operator_selection(message)

            elif self.state.step == 7:
                return self.process_parameter_values(message)

            elif self.state.step == 8:
                return self.opa_validation(message)

            else:
                # Invalid step - reset
                self.reset_conversation()
                return "Something went wrong. Let's start over. Please describe what you're looking for:"

        except Exception as e:
            print(f"Unexpected error in chatbot_func: {e}")
            self.reset_conversation()
            return "An unexpected error occurred. Please start again"

# Usage functions
def create_multi_param_chatbot(rt_module, dp_module, gen_rego_module=None):
    """Factory function to create a multi-parameter chatbot instance."""
    return MultiParameterChatbot(rt_module, dp_module, gen_rego_module)

# Example usage:
"""
# Initialize the chatbot
chatbot = create_multi_param_chatbot(
    rt_module=your_rt_module,
    dp_module=your_dp_module,
    gen_rego_module=your_gen_rego_module
)

# Use in conversation with enhanced navigation
response = chatbot.chatbot_func("Can you help generate rego policy with multiple combination check?")

# Users can now use navigation commands:
# - "help" for context-sensitive help
# - "previous" to go back one step
# - "back2" to go back two steps
# - "restart" to start completely over

# Example conversation flow:
# User: "I need rego policy for kubernetes"
# Bot: Shows use cases...
# User: "2"  # selects use case
# Bot: Shows vendors...
# User: "invalid input"
# Bot: "Invalid input for vendor selection. Please enter a number between 1 and 5 or type the exact vendor name.
#       Options:
#       Try again
#       Type 'help' for guidance
#       Type 'previous' to go back
#       Type 'restart' to start over"
# User: "previous"
# Bot: "Back to use case selection. Available use cases: ..."
"""
