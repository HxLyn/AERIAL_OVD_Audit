"""Print the versions used by the evaluation and figure scripts."""
import platform
import sys


def main():
    print('python', sys.version.split()[0], platform.platform())
    for name in ('numpy', 'matplotlib', 'PIL', 'pycocotools'):
        try:
            mod = __import__(name)
            version = getattr(mod, '__version__', 'unknown')
            print(name, version)
        except Exception as exc:
            print(name, 'MISSING', repr(exc))
    try:
        import torch
        print('torch', torch.__version__, 'cuda', torch.version.cuda)
    except Exception as exc:
        print('torch', 'MISSING', repr(exc))


if __name__ == '__main__':
    main()
