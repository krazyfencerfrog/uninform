"Archive Detective" by Example Author

Chapter 1 - Sub-Kinds, Assemblies, and Action Variables

A suspect is a kind of person.
A senior suspect is a kind of suspect.

A dossier is a kind of container. A dossier is usually closed and openable.
A brass clasp is a kind of thing.
A brass clasp is part of every dossier.
Every suspect carries a dossier.

Investigating is an action applying to one thing.
The investigating action has a text called the note-tag.
Understand "inspect [something]" or "check [something] over/closely/--" as investigating.

Setting action variables for investigating:
	if the noun is a person:
		now the note-tag is "WITNESS";
	otherwise:
		now the note-tag is "EVIDENCE".

Carry out investigating:
	say "[note-tag]: You log [the noun] carefully.".

Chapter 2 - Dynamic Table, Lists, and Text

Table of Clues
clue	priority
"torn folio"	2
"muddy boot"	1
--	--
--	--

The suspect list is a list of text that varies.
The suspect list is {"Vance", "Mercer"}.

The cipher line is a text that varies.
The cipher line is "FILE-42: folio".

Chapter 3 - Geography and Characters

The Reading Room is a room. "Green banker lamps illuminate oak study tables."
The Stacks is north of the Reading Room. "Narrow aisles smell of old vellum."

Professor Vance is a senior suspect in the Reading Room. "A sharp-eyed historian."
Archivist Mercer is a suspect in the Stacks. "A nervous cataloguer."

The ink blotter is in the Reading Room. "Stained with fresh violet ink."
The missing folio is in the Stacks. "A gilded medieval leaf."

Chapter 4 - Table Mutation, Lists, Regex, and Command Rewriting

After reading a command:
	if the player's command includes "please":
		cut the matched text;
	if the player's command matches "quickstatus":
		replace the player's command with "review".

Reviewing is an action applying to nothing.
Understand "review" as reviewing.

Carry out reviewing:
	sort the Table of Clues in priority order;
	say "Clues: ";
	repeat through the Table of Clues:
		say "[clue entry] ([priority entry]); ";
	say "[line break]Suspects ([number of entries in suspect list]): ";
	sort the suspect list;
	repeat with S running through the suspect list:
		say "[S] ";
	say "[line break]".

Logging is an action applying to one topic.
Understand "log [text]" as logging.

Carry out logging:
	let T be "[topic understood]" in upper case;
	if the number of blank rows in the Table of Clues is greater than 0:
		choose a blank row in the Table of Clues;
		now the clue entry is T;
		now the priority entry is 3;
	add T to the suspect list;
	say "Logged [T] ([number of characters in T] chars, word 1: [word number 1 in T]).".

Clearing clues is an action applying to nothing.
Understand "clear top clue" as clearing clues.

Carry out clearing clues:
	choose row 1 in the Table of Clues;
	blank out the whole row;
	remove "Mercer" from the suspect list, if present;
	say "Cleared top clue row and updated suspect list.".

Decoding is an action applying to nothing.
Understand "decode" as decoding.

Carry out decoding:
	let M be the cipher line;
	replace the text "folio" in M with "manuscript";
	if M matches the regular expression "FILE-(<0-9>+):":
		say "Decoded box [text matching subexpression 1] -> [M].";
	otherwise:
		say "No cipher match.".

Chapter 5 - Missing Noun Recovery, Guards, and Conversation

Understand "inspect" as investigating.

Rule for supplying a missing noun while investigating:
	if the location is the Reading Room:
		now the noun is the ink blotter;
	otherwise:
		now the noun is the missing folio.

Instead of asking Professor Vance about "folio":
	say "Vance adjusts his glasses. 'Check the Stacks—Mercer was near aisle four.'".

Instead of telling Archivist Mercer about "folio":
	say "Mercer pales. 'I only moved it to protect the binding!'".

Instead of jumping in the presence of Professor Vance:
	say "Vance raises a disapproving eyebrow.".

Before investigating the ink blotter for the second time:
	say "On a second look, the violet ink matches the missing folio's margin!".

After taking the missing folio:
	say "Case closed! You recover the missing folio intact.";
	end the story finally saying "The archive mystery is solved.".
