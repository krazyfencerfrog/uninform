"Chronicle of the Fog" by Example Author

The story headline is "A Coastal Vignette".
The story genre is "Mystery".
The release number is 2.
Use undo prevention.

When play begins:
	now the story viewpoint is first person plural;
	now the story tense is past tense;
	now the left hand status line is "[location] ([turn count])";
	now the right hand status line is "[time of day]".

Chapter 1 - Geography and Pluralization

To stand is a verb. To gleam is a verb. To enter is a verb. To raise is a verb. To echo is a verb. To part is a verb. To keep is a verb. To squint is a verb. To reveal is a verb. To turn is a verb. To guide is a verb.

The Stone Pier is a room. "[We] [stand] on slick granite planks wrapped in [italic type]salt mist[roman type] [unicode 8212] a brass horn [gleam] nearby."
The Lighthouse Keep is north of the Stone Pier. "[We] [enter] a round whitewashed tower."

The foghorn is fixed in place in the Stone Pier. "Stamped with [fixed letter spacing]BEACON-04[roman type] and literal [bracket]brackets[close bracket]."
The binoculars are a plural-named thing in the Stone Pier. The indefinite article of the binoculars is "a pair of". "Heavy brass-rimmed lenses."
The driftwood is an ambiguously plural thing in the Stone Pier. "Bleached grey timber."

A sea glass is a kind of thing. The printed plural name of a sea glass is "shards of sea glass".
Two sea glasses are in the Stone Pier.

The lighthouse keeper is a woman in the Lighthouse Keep. "Wrapped in an oilskin coat."
The silver whistle is carried by the lighthouse keeper. "Hidden inside her coat pocket."

Chapter 2 - Custom Activity and Printing Hooks

Signaling something is an activity on things.

Before signaling a thing (called item):
	say "[bold type]Preparing signal:[roman type] [we] [raise] [the item]. ".

For signaling a thing (called item):
	say "[The item] [echo] across the harbor.".

After signaling a thing (called item):
	say " The fog [part] briefly.".

Rule for printing the name of the foghorn:
	say "weathered brass foghorn".

After printing the name of the binoculars:
	say " (lens caps off)".

Rule for writing a paragraph about the lighthouse keeper:
	say "Beside the stairwell, [the lighthouse keeper] [keep] watch over the harbor.".

Rule for deciding the concealed possessions of the lighthouse keeper:
	if the particular possession is the silver whistle:
		yes.

Chapter 3 - Custom Rulebook and Ordering

The harbor check rules is a rulebook.

A harbor check rule (this is the visibility check rule):
	say "[We] [squint] into the mist [regarding the binoculars][they] [reveal] the channel buoy. ".

A harbor check rule (this is the tide check rule):
	say "The tide [turn] below the pier. ".

The tide check rule is listed before the visibility check rule in the harbor check rules.

Surveying is an action applying to nothing.
Understand "survey" as surveying.

Carry out surveying:
	follow the harbor check rules.

Sounding is an action applying to one thing.
Understand "sound [something]" as sounding.

Carry out sounding:
	carry out the signaling activity with the noun;
	if the noun is the foghorn:
		say "[We] [guide] the ferry safely home.";
		end the story finally saying "The harbor clears at dawn.".
