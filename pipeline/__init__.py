__version__ = "0.2.1"

try:
    import resource
except ImportError:     # Windows has no such limit
    resource = None

MANY = 4096

if resource:    # macOS lets a program open only 256 files, and five sessions of four probes already need more
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft != resource.RLIM_INFINITY and soft < MANY:
        resource.setrlimit(resource.RLIMIT_NOFILE, (MANY if hard == resource.RLIM_INFINITY else min(MANY, hard), hard))
