# Sample planted threads (5 train, 2 held-out)

### T11 | target 1024 | prompt 1005 tok | mid | fact tokens 561-583, question at 989

    Them: Okay Rebecca, well I think you ' Ve given me a clear impression of your positive qualities, but let's talk a little bit about your weaknesses.
    ... (17 turns) ...
    Them: Our new goldfish is Truffle
    Me: Okay, Truffle.
    ... (24 turns) ...
    Them: What did we call the goldfish?
    -> reply: Truffle, I think!

### T18 | target 2048 | prompt 2042 tok | start | fact tokens 74-107, question at 2028

    Them: My new extension at the office is 5449
    Me: 5449, noted.
    ... (106 turns) ...
    Them: What's my office extension?
    -> reply: 5449! You told me earlier.

### T1 | target 512 | prompt 501 tok | early | fact tokens 116-140, question at 485 | distractor T46

    Them: Can you tell me how to reach the bank please?
    ... (1 turns) ...
    Them: My sister Casimir is flying in next week
    Me: Casimir, noted.
    ... (4 turns) ...
    Them: The key for the shed is on the hook marked 757
    ... (9 turns) ...
    Them: What's my sister's name again?
    -> reply: You said Casimir.

### T28 | target 256 | prompt 249 tok | start | fact tokens 74-102, question at 233

    Them: We're having dinner at Little Owl on Friday
    Me: Little Owl, noted.
    ... (6 turns) ...
    Them: Where are we having dinner on Friday?
    -> reply: Pretty sure it's Little Owl.

### T32 | target 1024 | prompt 1009 tok | early | fact tokens 262-286, question at 992

    Them: I booked a double room for tonight. My name is Ruth Joy.
    ... (11 turns) ...
    Them: The best pizza is at Cedar House, trust me
    Me: Cool, thanks!
    ... (40 turns) ...
    Them: Where did I say the best pizza is?
    -> reply: You said Cedar House.

### H4 | target 2048 | prompt 2014 tok | start | fact tokens 74-107, question at 2000 | distractor H3

    Them: The combination for the safe is 3670
    Me: Okay, 3670.
    ... (32 turns) ...
    Them: Our hamster is called Pepperoni
    ... (65 turns) ...
    Them: What's the safe combination?
    -> reply: 3670, I think!

### H8 | target 4096 | prompt 4094 tok | mid | fact tokens 2424-2444, question at 4079

    Them: in China at least, coffee is often associated with an exotic, well-to-do bourgeois lifestyle. Coffee is often considered a hobby of the well-educated, middle-class people.
    ... (115 turns) ...
    Them: The museum is on Holloway Street
    Me: Sounds good.
    ... (96 turns) ...
    Them: What street is the museum on?
    -> reply: Pretty sure it's Holloway.
