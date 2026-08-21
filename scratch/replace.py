import os

original_file = r'e:\26.AI-VIN\Track 02\Track2_Day21_2A202601414\guild_lab.md'
replacement_file = r'e:\26.AI-VIN\Track 02\Track2_Day21_2A202601414\scratch\replacement.md'

with open(original_file, 'r', encoding='utf-8') as f:
    content = f.read()

with open(replacement_file, 'r', encoding='utf-8') as f:
    replacement = f.read()

split_marker = '## 5. BƯỚC 2 - Pipeline CI/CD tự động'
start_idx = content.find(split_marker)

if start_idx == -1:
    print("Error: Split marker not found.")
    exit(1)

part1 = content[:start_idx]
new_content = part1 + replacement

with open(original_file, 'w', encoding='utf-8') as f:
    f.write(new_content)

print("File successfully replaced.")
