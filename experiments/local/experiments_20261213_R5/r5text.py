from mmdet.registry import TRANSFORMS
@TRANSFORMS.register_module()
class R5Text:
 def __init__(self,words):self.words=tuple(words)
 def __call__(self,results):
  results['text']=self.words
  return results
