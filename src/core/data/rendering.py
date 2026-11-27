"""Native prompt rendering policy; canonical records never contain token lengths."""
class PromptRenderer:
    def __init__(self, tokenizer, apply_chat_template_kwargs=None, *, mode='chat'):
        if mode not in {'chat', 'raw_text'}:
            raise ValueError(f'Unsupported prompt mode: {mode}')
        self.tokenizer = tokenizer
        self.kwargs = dict(apply_chat_template_kwargs or {})
        if {'tokenize', 'add_generation_prompt'} & self.kwargs.keys():
            raise ValueError('PromptRenderer owns tokenize and add_generation_prompt.')
        self.mode = mode

    def render(self, messages):
        if self.mode == 'raw_text' or self.tokenizer is None:
            if any(not isinstance(m['content'], str) for m in messages):
                raise ValueError('Raw text rendering requires text messages.')
            return '\n\n'.join(m['content'] for m in messages)
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **self.kwargs)

    def token_ids(self, messages):
        if self.tokenizer is None:
            raise ValueError('A tokenizer is required for prompt token IDs.')
        if self.mode == 'raw_text':
            return self.tokenizer.encode(self.render(messages), add_special_tokens=True)
        return self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, **self.kwargs)
