"Expedition Camp" by Example Author

Chapter 1 - Kinds, Relations, and Table

A gear-item is a kind of thing.
A gear-item can be packed or unpacked. A gear-item is usually unpacked.

Allocation relates various things to one person.
The verb to belong to means the allocation relation.

Table of Checkpoints
code	elevation
"alpha"	3200
"beta"	4500

The blizzard active is a truth state that varies. The blizzard active is false.
The radio checked is a truth state that varies. The radio checked is false.

Chapter 2 - Geography, Characters, and Gear

The Base Camp is a room. "Tents huddle below the ridge. [one of]Wind rattles the canvas.[or]Snow dusts the guy-lines.[or]A distant eagle cries.[cycling]".
The High Ridge is north of the Base Camp. "A windswept crest overlooking the glacier."

The guide is a man in the Base Camp. "Tenzing checks the crampon straps calmly."
The ice axe is a gear-item in the Base Camp. "A forged steel mountaineering axe."
The climbing rope is a gear-item in the Base Camp. "A coiled braided rope."
The ice axe belongs to the guide.

The supply locker is a closed openable container in the Base Camp. "An aluminum expedition locker."
The flare gun is a gear-item inside the supply locker. "A bright orange signal flare gun."

Chapter 3 - Scope, Persuasion, and Autonomous NPC

After deciding the scope of the player:
	if the location is the Base Camp:
		place the contents of the supply locker in scope.

Persuasion rule for asking someone to try taking something:
	if the person asked is the guide:
		persuasion succeeds;
	otherwise:
		persuasion fails.

Every turn when the turn count is 2:
	if the guide does not carry the ice axe:
		try the guide taking the ice axe.

Instead of doing something other than waiting when the blizzard active is true:
	say "A sudden squall hits! Wait it out first.".

Every turn when the turn count is 3:
	now the blizzard active is true;
	say "A brief whiteout sweeps across the camp!".

After waiting when the blizzard active is true:
	now the blizzard active is false;
	say "The squall clears as quickly as it arrived.".

Chapter 4 - Custom Actions, Grammar Tokens, and Text Checks

Understand "pick [something] up/--" as taking.

Packing is an action applying to one thing.
Understand "pack [things]" as packing.

Carry out packing:
	if the noun is a gear-item:
		now the noun is packed;
		now the noun belongs to the guide;
		say "You pack [the noun] and assign it to Tenzing.";
	otherwise:
		say "No need to pack [the noun].".

Unassigning is an action applying to one thing.
Understand "unassign [something]" as unassigning.

Carry out unassigning:
	now the noun does not belong to the guide;
	say "You remove [the noun] from Tenzing's roster.".

Greeting is an action applying to one thing.
Understand "hail [someone]" as greeting.

Carry out greeting:
	if the player can see the guide:
		say "You wave to [the noun], who gives a brisk thumbs-up.";
	otherwise:
		say "No one is nearby to hail.".

Radioing is an action applying to one visible thing.
Understand "radio [any room]" as radioing.

Carry out radioing:
	now the radio checked is true;
	say "Static crackles as you ping [the noun] on channel 4: ";
	repeat with N running from 1 to 3:
		say "[N]... ";
	say "signal clear.".

Transmitting is an action applying to one topic.
Understand "transmit [text]" as transmitting.

Carry out transmitting:
	let raw be "[topic understood]";
	let L be raw in lower case;
	say "Logged '[the player's command]' ([number of words in raw] words). ";
	if raw matches the text "ALPHA":
		say "Exact uppercase beacon confirmed. ";
	if there is a code of L in the Table of Checkpoints:
		say "Checkpoint [L] verified at [elevation corresponding to a code of L in the Table of Checkpoints]m.";
	otherwise:
		say "Unknown checkpoint code.".

Lashing it to is an action applying to two things.
Understand "lash [something] to [something]" or "lash [something]" as lashing it to.

Rule for supplying a missing second noun while lashing:
	now the second noun is the supply locker.

Carry out lashing it to:
	say "You lash [the noun] securely to [the second noun].".

Instead of answering the guide that "ready":
	say "Tenzing nods. 'Good—pack all gear, check the radio, and depart when ready.'".

Chapter 5 - Custom Rulebook, Abide By, and Ending

The launch safety rules is a rulebook.

A launch safety rule (this is the stale weather rule):
	say "Old weather bulletin ignored.";
	rule fails.

The stale weather rule does nothing.

A launch safety rule (this is the gear readiness rule):
	if every gear-item in the Base Camp is packed and the radio checked is true:
		say "Every gear item is packed and radio checks passed—cleared for ascent!";
		make no decision;
	otherwise:
		say "Pack all gear in Base Camp and radio the High Ridge before departing.";
		rule fails.

Departing is an action applying to nothing.
Understand "depart" as departing.

Carry out departing:
	abide by the launch safety rules;
	end the story finally saying "Your expedition sets off for the summit!".
