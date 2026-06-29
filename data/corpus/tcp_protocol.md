# The Transmission Control Protocol (TCP)

TCP is a connection-oriented transport protocol that provides reliable, ordered,
and error-checked delivery of a stream of bytes between applications running on
hosts communicating over an IP network. It sits at the transport layer of the
Internet protocol suite, above IP and below application protocols like HTTP.

## The three-way handshake

Before any data is exchanged, TCP establishes a connection using a three-way
handshake: the client sends a SYN segment, the server replies with SYN-ACK, and
the client answers with an ACK. This synchronizes sequence numbers on both ends
so that bytes can be reassembled in the correct order.

## Reliability and flow control

TCP guarantees delivery by numbering every byte and requiring acknowledgements.
Segments that are lost or corrupted are retransmitted. A sliding-window mechanism
provides flow control, preventing a fast sender from overwhelming a slow
receiver, while congestion-control algorithms such as slow start and congestion
avoidance adapt the sending rate to network conditions.
