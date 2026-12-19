import tokenizers,json,sys
tok=tokenizers.Tokenizer.from_file(sys.argv[1]+'/tokenizer.json')
words=json.load(open('../_p1_20261217/dev/input.json'))['words']
print(json.dumps([tok.encode(x).ids for x in words]))
