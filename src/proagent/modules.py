from openai import OpenAI
from rich import print as rprint
import os
import time
from typing import Union
from .utils import convert_messages_to_prompt, retry_with_exponential_backoff

# Throttle after each successful API call (legacy default was 10s). Override via --api_sleep or API_SLEEP_SECONDS.
DEFAULT_API_SLEEP = float(os.environ.get("API_SLEEP_SECONDS", "1.0"))
DEFAULT_API_ERROR_SLEEP = float(os.environ.get("API_ERROR_SLEEP_SECONDS", "5.0"))

# Refer to https://platform.openai.com/docs/models/overview
TOKEN_LIMIT_TABLE = {
    "text-davinci-003": 4080,
    "gpt-3.5-turbo": 4096,
    "gpt-3.5-turbo-0301": 4096,
    "gpt-3.5-turbo-16k": 16384,
    "gpt-4": 8192,
    "gpt-4-0314": 8192,
    "gpt-4-32k": 32768,
    "gpt-4-32k-0314": 32768,
    "gpt-5.1": 128000,
    "gpt-4o-mini": 128000,
}


class Module(object):
    """
    This module is responsible for communicating with GPTs.
    """
    def __init__(self, 
                 role_messages, 
                 model="gpt-5.1",
                 retrival_method="recent_k",
                 K=3,
                 api_sleep=None,
                 api_error_sleep=None):
        '''
        args:  
        use_similarity: 
        dia_num: the num of dia use need retrival from dialog history
        '''

        self.model = model
        self.retrival_method = retrival_method
        self.K = K
        self.api_sleep = DEFAULT_API_SLEEP if api_sleep is None else float(api_sleep)
        self.api_error_sleep = DEFAULT_API_ERROR_SLEEP if api_error_sleep is None else float(api_error_sleep)

        self.chat_model = True if "gpt" in self.model else False
        self.instruction_head_list = role_messages
        self.dialog_history_list = []
        self.current_user_message = None
        self.cache_list = None
        # Last API call snapshot (for episode evidence export)
        self.last_query_messages = None
        self.last_raw_response = None

    def add_msgs_to_instruction_head(self, messages: Union[list, dict]):
        if isinstance(messages, list):
            self.instruction_head_list += messages
        elif isinstance(messages, dict):
            self.instruction_head_list += [messages]

    def add_msg_to_dialog_history(self, message: dict):
        self.dialog_history_list.append(message)
    
    def get_cache(self)->list:
        if self.retrival_method == "recent_k":
            if self.K > 0:
                return self.dialog_history_list[-self.K:]
            else: 
                return []
        else:
            return None 
           
    @property
    def query_messages(self)->list:
        return self.instruction_head_list + self.cache_list + [self.current_user_message]
    
    def _make_client(self, key, api_base=None):
        client_kwargs = {"api_key": key}
        if api_base:
            client_kwargs["base_url"] = api_base
        return OpenAI(**client_kwargs)

    @retry_with_exponential_backoff
    def query(self, key, api_base=None, stop=None, temperature=0.0, debug_mode = 'Y', trace = True):
        client = self._make_client(key, api_base)
        rec = self.K  
        if trace == True: 
            self.K = 0 
        self.cache_list = self.get_cache()
        messages = self.query_messages
        if trace == False: 
            messages[len(messages) - 1]['content'] += " Based on the failure explanation and scene description, analyze and plan again." 
        self.K = rec
        self.last_query_messages = [dict(m) for m in messages]
        response = "" 
        get_response = False
        retry_count = 0
        
        while not get_response:  
            if retry_count > 3:
                rprint("[red][ERROR][/red]: Query GPT failed for over 3 times!")
                self.last_raw_response = ""
                return ""
            try:  
                if self.model in ['text-davinci-003']:
                    prompt = convert_messages_to_prompt(messages) 
                    response = client.completions.create(
                        model=self.model,
                        prompt=prompt,
                        stop=stop,
                        temperature=temperature, 
                        max_tokens=256,
                    )
                    self._sleep_after_success()
                elif self.chat_model or 'gpt' in self.model:
                    response = client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        stop=stop,
                        temperature=temperature, 
                        max_tokens=256,
                    )
                    self._sleep_after_success()
                else:
                    raise Exception(f"Model {self.model} not supported.")
                
                get_response = True

            except Exception as e:
                retry_count += 1
                rprint("[red][OPENAI ERROR][/red]:", e)
                self._sleep_after_error(e)
        parsed = self.parse_response(response)
        self.last_raw_response = parsed if isinstance(parsed, str) else str(parsed)
        return parsed

    def _sleep_after_success(self):
        if self.api_sleep > 0:
            time.sleep(self.api_sleep)

    def _sleep_after_error(self, error):
        delay = self.api_error_sleep
        err = str(error).lower()
        if "429" in err or "rate" in err or "limit" in err:
            delay = max(delay, 10.0)
        if delay > 0:
            time.sleep(delay)

    def parse_response(self, response):
        if self.model == 'claude': 
            return response 
        elif self.model in ['text-davinci-003']:
            return response.choices[0].text
        elif self.chat_model or 'gpt' in self.model:
            return response.choices[0].message.content

    def restrict_dialogue(self):
        """
        The limit on token length for gpt-3.5-turbo-0301 is 4096.
        If token length exceeds the limit, we will remove the oldest messages.
        """
        limit = TOKEN_LIMIT_TABLE[self.model]
        print(f'Current token: {self.prompt_token_length}')
        while self.prompt_token_length >= limit:
            self.cache_list.pop(0)
            self.cache_list.pop(0)
            self.cache_list.pop(0)
            self.cache_list.pop(0)
            print(f'Update token: {self.prompt_token_length}')
        
    def reset(self):
        self.dialog_history_list = []
        self.last_query_messages = None
        self.last_raw_response = None

