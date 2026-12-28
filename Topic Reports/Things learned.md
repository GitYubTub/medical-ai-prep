<img width="737" height="764" alt="image" src="https://github.com/user-attachments/assets/31e5018b-50e2-4984-aa33-db1eff143c6e" />
"cat" ─► token ─► token ID ─► embedding vector ─► transformer layers ─► next-token probabilities
                              [0.21, -1.34, ...]      ↑              ↑
                                              activations      parameters
                                           (numbers flowing    (numbers stored
                                            through, change     in the model,
                                            every input)        learned in training)
