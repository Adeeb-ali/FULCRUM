"""The words step on the PC: TinyChat-Z2's golden model (SmolLM2-135M-Instruct in the exact integer maths of the
TinyChat FPGA core), so the PC writes the same text the board will write, token for token.

Needs the TinyChat-Z2 project (env TINYLLM_DIR, default ~/FPGA_project/llm/tinyLLM) and its Python env
(quantization/env/venv: torch).   python llm_golden.py "objects: 2 people (left), 1 car (centre)"
"""
import os, sys, time

TINY = os.environ.get('TINYLLM_DIR', os.path.expanduser('~/FPGA_project/llm/tinyLLM'))
sys.path.insert(0, os.path.join(TINY, 'quantization'))
sys.path.insert(0, os.path.join(TINY, 'jupyter', 'optimised_tinyllm', 'src'))
NV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, NV)


class GoldenChat:
    def __init__(self):
        import torch
        from golden.model import GoldenModel
        from tokenizer import Tokenizer
        self.torch = torch
        self.gm = GoldenModel()
        self.tok = Tokenizer(os.path.join(TINY, 'quantization', 'models', 'fp32', 'tokenizer.json'))

    def generate(self, user, max_new_tokens=80):
        """greedy decoding, like TinyChat2.generate on the board -> (text, token ids, seconds)."""
        ids = self.tok.encode(self.tok.chat_prompt(user))
        cache = self.gm.new_cache(); t0 = time.time(); out = []
        logits = self.gm.forward(self.torch.tensor(ids), cache)
        for _ in range(max_new_tokens):
            nxt = int(self.torch.argmax(logits[-1]))
            out.append(nxt)
            if nxt in self.tok.eos_ids:
                break
            logits = self.gm.forward(self.torch.tensor([nxt]), cache)
        return self.tok.decode(out), out, time.time() - t0


if __name__ == '__main__':
    import json
    gc = GoldenChat()
    if len(sys.argv) > 2 and sys.argv[1] == '--json':            # used by nightvision.py --pc
        prompts = json.load(open(sys.argv[2])); out = []
        for p in prompts:
            text, ids, s = gc.generate(p)
            out.append({'prompt': p, 'text': text.replace('<|im_end|>', '').strip(), 'ids': ids,
                        'llm': {'prompt_s': 0.0, 'gen_s': s, 'new_tokens': len(ids), 'tok_per_s': len(ids) / s}})
            print('  %s\n    -> %s' % (p, out[-1]['text'])); sys.stdout.flush()
        json.dump(out, open(sys.argv[2] + '.out', 'w'), indent=1)
    else:
        import nv_core as nc
        for facts in sys.argv[1:] or ['two people across the picture and a car on the right', 'a dog in the middle',
                                      'three cars across the picture and a bus on the right']:
            text, ids, s = gc.generate(nc.llm_prompt(facts))
            print('FACTS: %s\nTEXT : %s\n(%d tokens, %.0f s on the PC)\n' % (facts, text.strip(), len(ids), s))
