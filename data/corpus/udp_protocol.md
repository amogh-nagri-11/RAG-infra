# The User Datagram Protocol (UDP)

UDP is a connectionless transport protocol. Unlike TCP, it performs no handshake,
keeps no connection state, and offers no guarantee that datagrams arrive, arrive
in order, or arrive only once. It simply wraps application data in a small header
and hands it to IP.

That lack of guarantees is the point. Without acknowledgements, retransmission, or
congestion control, UDP has very low overhead and latency, so it suits real-time
traffic where a late packet is worse than a lost one: live video and voice over
IP, online games, and DNS queries. Applications that need reliability build it
themselves on top of UDP, or use TCP instead.
