"""`dub ui`: a page on this computer to see the video folders and send videos to be dubbed.

library.py finds the videos and what became of each (dubbed, queued, being dubbed, failed);
server.py serves the page, keeps the queue and starts the dubs (dub.runs) one batch at a time.
"""
