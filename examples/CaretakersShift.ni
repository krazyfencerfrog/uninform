"Caretaker's Shift" by Example Author

Chapter 1 - Settings and Regions

The carrying capacity of the player is 3.

The Manor House is a region.
The West Wing is a region. The West Wing is in the Manor House.
The Grounds is a region.

The Entry Hall is a room in the Manor House. "A high-ceilinged hall. The mahogany paneling [if the silver signet is carried by the player]seems to gleam approvingly[otherwise]waits in quiet gloom[end if]."
The Study is a room in the West Wing. "Tall bookcases flank a fireplace."
The Study is north of the Entry Hall.
The Pantry is inside from the Entry Hall. It is in the Manor House. "A narrow room lined with cedar shelves."
The Garden Courtyard is outside from the Entry Hall. It is in the Grounds. "Gravel paths wind past clipped hedges."

The rain patter is a backdrop. It is everywhere. "Soft rain taps steadily against the windowpanes."
The hearth warmth is a backdrop. It is in the Entry Hall and the Study. "A faint scent of cedar smoke lingers."

Chapter 2 - Objects, Containers, and Characters

The marble bust is scenery in the Entry Hall. "A stern likeness of the manor's founder."
The brass latch is scenery in the Entry Hall. "A bolted latch near the wainscot."
The heavy planter is fixed in place in the Garden Courtyard. "A stone urn brimming with ivy."
The hidden ledger is undescribed in the Pantry. "A ciphered leather ledger."

The reading booth is an enterable openable open container in the Study. "A cushioned oak reading alcove."
The velvet cushion is inside the reading booth. "Tufted crimson velvet."
The oak strongbox is a closed openable lockable locked container in the Pantry. "Reinforced with iron straps."
The iron key is in the Garden Courtyard. The iron key unlocks the oak strongbox.
The silver signet is inside the oak strongbox. "A heavy ring bearing the Ravenwood crest."

The pendulum clock is fixed in place in the Entry Hall. "A tall walnut clock."
Understand "chronometer" or "timepiece" as the pendulum clock.
The winding key is part of the pendulum clock. "A small brass crank fitted into the clock face."

The display tray is a supporter in the Study. "A velvet-lined tray on the desk."
The wax candle is on the display tray. "An unlit beeswax taper."

The steward is a man in the Study. "The elderly head steward, immaculate in charcoal wool."
The brass monocle is carried by the steward. "A polished brass monocle on a silk cord."

Chapter 3 - Speak Table

Table of Manor Records
topic	reply
"signet/seal"	"The silver signet belongs on the display tray in the Study before dawn."
"ledger"	"Only the steward can decipher the old shorthand inside the hidden ledger."
"clock/chronometer"	"Wind the pendulum clock gently; its chime steadies the whole house."

Querying is an action applying to one topic.
Understand "ask steward about [text]" or "consult [text]" as querying.

Carry out querying:
	if the topic understood is a topic listed in the Table of Manor Records:
		say "[reply entry][line break]";
	otherwise:
		say "The steward adjusts his monocle. 'Nothing in the manor logs about that.'[line break]".

Chapter 4 - Custom Actions, Perspective, and State Changes

Prying it with is an action applying to two things.
Understand "pry [something] with [something]" as prying it with.
Understand "use [something] on [something]" as prying it with (with nouns reversed).

Carry out prying it with:
	if the noun is the brass latch and the second noun is the iron key:
		now the brass latch is not scenery;
		now the heavy planter is portable;
		now the hidden ledger is described;
		say "The latch clicks open, revealing the hidden ledger in the Pantry.";
	otherwise:
		say "That does not budge."

Peeking under is an action applying to one thing.
Understand "peek under [something]" as peeking under.

Instead of peeking under the velvet cushion:
	if the player is in the reading booth:
		say "Tucked beneath the cushion is a note: 'The iron key rests in the Garden Courtyard.'";
	otherwise:
		say "Step inside the reading booth first."

Becoming the steward is an action applying to nothing.
Understand "become steward" as becoming the steward.

Carry out becoming the steward:
	now the player is the steward;
	say "You step into the steward's shoes and see the manor with his practiced eye."

Returning to self is an action applying to nothing.
Understand "become self" as returning to self.

Carry out returning to self:
	now the player is yourself;
	say "You return to your own perspective."

Instead of examining the hidden ledger:
	if the player is the steward:
		say "As the steward, you read the cipher easily: 'Place the silver signet on the display tray.'";
	otherwise:
		say "The steward's cramped shorthand is unreadable to your eyes."

Instead of examining the player:
	say "A weary night caretaker with a keyring and a checklist."

Instead of touching:
	if the noun is the player:
		say "You straighten your coat collar against the draft.";
	otherwise:
		continue the action.

Instead of turning the winding key:
	move the wax candle to the Entry Hall;
	now the winding key is part of the oak strongbox;
	say "The clock chimes softly; a hidden draught shifts the wax candle to the Entry Hall."

After putting the silver signet on the display tray:
	remove the wax candle from play;
	say "The silver signet settles cleanly onto the velvet tray. The night shift is complete!";
	end the story finally saying "Ravenwood Manor rests in good order.".

After dropping the silver signet:
	if the location is the Garden Courtyard:
		end the story saying "The signet slips into a storm drain and is lost in the dark.";
	otherwise:
		say "You set the silver signet down carefully.".
